"""Reference spheroids, geodetic coordinates, and local tangent frames."""

import numpy as np

from .optimization import _finite_scalar, _positive_scalar
from .robotics_transforms import _real


_UNITS = {
    "meter": (1., ("m", "meter", "metre")),
    "kilometer": (1000., ("km", "kilometer", "kilometre")),
    "centimeter": (0.01, ("cm", "centimeter", "centimetre")),
    "millimeter": (0.001, ("mm", "millimeter", "millimetre")),
    "foot": (0.3048, ("ft", "foot", "feet")),
    "mile": (1609.344, ("mi", "mile")),
    "nautical mile": (1852., ("nm", "nmi", "nautical mile")),
}
_ELLIPSOIDS = {
    7030: ("WGS 84", 6378137., 298.257223563, ("wgs84",)),
    7043: ("WGS 72", 6378135., 298.26, ("wgs72",)),
    7019: ("GRS 1980", 6378137., 298.257222101, ("grs80", "grs1980")),
    7001: ("Airy 1830", 6377563.396, 299.3249646, ("airy", "airy1830")),
    7004: ("Bessel 1841", 6377397.155, 299.1528128, ("bessel", "bessel1841")),
    7008: ("Clarke 1866", 6378206.4, 294.9786982, ("clarke66", "clarke1866")),
    7022: ("International 1924", 6378388., 297., ("international", "international1924", "intl24")),
}
_SPHERES = {"earth": 6371000., "moon": 1737400.}


def _unit(length, default):
    if length is None or length == "":
        return default, 1.
    if isinstance(length, str):
        label = length.strip().lower()
        for name, (scale, aliases) in _UNITS.items():
            if label in aliases or (label.endswith("s") and label[:-1] in aliases):
                return name, scale
    raise ValueError("Supply a supported length unit, such as meter, kilometer or foot")


def _shape_info(name, a, flat, unit):
    return {
        "Name": name, "LengthUnit": unit, "SemimajorAxis": a, "SemiminorAxis": a * (1 - flat),
        "Flattening": flat, "InverseFlattening": 1 / flat if flat else np.inf,
        "Eccentricity": np.sqrt(flat * (2 - flat)), "MeanRadius": a * (1 - flat / 3),
    }


def referenceEllipsoid(name="Unit Sphere", lengthUnit=None, *, SemimajorAxis=None, Flattening=None):
    """Create a numerical reference spheroid from a supported EPSG name or code.

    The result is a dictionary. The default unit sphere can be customized
    with SemimajorAxis and Flattening, with the axes expressed in lengthUnit.

    Example: ellipsoid = referenceEllipsoid('GRS80', 'km')
    """
    if isinstance(name, str):
        key = "".join(c for c in name.lower() if c.isalnum())
        entry = next((v for v in _ELLIPSOIDS.values() if key in v[3]), None)
    else:
        key = None
        code = _finite_scalar(name, "EPSG code")
        entry = _ELLIPSOIDS.get(code)
    if key == "unitsphere":
        unit, _ = _unit(lengthUnit, "")
        a = 1. if SemimajorAxis is None else _positive_scalar(SemimajorAxis, "SemimajorAxis")
        f = 0. if Flattening is None else _finite_scalar(Flattening, "Flattening")
        if not 0 <= f < 1:
            raise ValueError("Oblate spheroidal flattening must be in [0, 1)")
        return _shape_info("Unit Sphere" if a == 1 and f == 0 else "Custom", a, f, unit)
    if entry is None or SemimajorAxis is not None or Flattening is not None:
        raise ValueError("Supply a supported EPSG ellipsoid name/code, or customize the default spheroid")
    label, a, inverse, _ = entry
    unit, scale = _unit(lengthUnit, "meter")
    return _shape_info(label, a / scale, 1 / inverse, unit)


def wgs84Ellipsoid(lengthUnit="meter"):
    """Return WGS 84 reference ellipsoid parameters in the requested length unit.

    Example: earth = wgs84Ellipsoid('km')
    """
    return referenceEllipsoid(7030, lengthUnit)


def referenceSphere(name="Unit Sphere", lengthUnit=None, *, Radius=None):
    """Return a unit, Earth, Moon or custom reference sphere dictionary.

    Example: sphere = referenceSphere('earth', 'km')
    """
    if not isinstance(name, str):
        raise ValueError("Supply a sphere name")
    key = " ".join(name.lower().split())
    unit, scale = _unit(lengthUnit, "" if key == "unit sphere" else "meter")
    if Radius is not None:
        radius = _positive_scalar(Radius, "Radius")
    elif key == "unit sphere":
        radius = 1.
    elif key in _SPHERES:
        radius = _SPHERES[key] / scale
    else:
        raise ValueError("Supported spheres are Unit Sphere, Earth and Moon")
    result = _shape_info(name, radius, 0., unit)
    result["Radius"] = radius
    return result


def _axes(spheroid, *, legacy=False):
    if isinstance(spheroid, dict):
        if "SemimajorAxis" not in spheroid or "Flattening" not in spheroid:
            raise ValueError("Use a spheroid from referenceEllipsoid or referenceSphere")
        a = _positive_scalar(spheroid["SemimajorAxis"], "SemimajorAxis")
        flat = _finite_scalar(spheroid["Flattening"], "Flattening")
        if not 0 <= flat < 1:
            raise ValueError("Spheroid flattening must be in [0, 1)")
        return a, flat * (2 - flat)
    if legacy:
        pair = _real(spheroid, "Spheroid")
        if pair.size == 2:
            a, e = pair.reshape(-1)
            if a > 0 and 0 <= e < 1:
                return a, e * e
    raise ValueError("Supply a reference spheroid dictionary")


def _angle_scale(angleUnit):
    if not isinstance(angleUnit, str) or angleUnit.lower() not in ("degrees", "radians"):
        raise ValueError("Angle units must be 'degrees' or 'radians'")
    return np.pi / 180 if angleUnit.lower() == "degrees" else 1.


def _angles(lat, lon, angleUnit):
    scale = _angle_scale(angleUnit)
    phi, lam = _real(lat, "Latitude") * scale, _real(lon, "Longitude") * scale
    if np.any(np.abs(phi) > np.pi / 2):
        raise ValueError("Latitude must lie between the south and north poles")
    return phi, lam


def _coslat(phi):
    return np.where(np.abs(phi) == np.pi / 2, 0., np.cos(phi))


def geodetic2ecef(spheroid, lat, lon, h, angleUnit="degrees"):
    """Convert geodetic latitude, longitude and height to Earth-fixed Cartesian coordinates.

    Heights and Cartesian values use the spheroid's length unit. Supports
    the legacy (lat, lon, h, spheroid) ordering in radians.

    Example: x, y, z = geodetic2ecef(wgs84Ellipsoid(), 48.8562, 2.3508, 67.4)
    """
    legacy = not isinstance(spheroid, dict)
    if legacy:
        spheroid, lat, lon, h, angleUnit = h, spheroid, lat, lon, "radians"
    a, e2 = _axes(spheroid, legacy=legacy)
    phi, lam = _angles(lat, lon, angleUnit)
    altitude = _real(h, "Ellipsoidal height")
    phi, lam, altitude = np.broadcast_arrays(phi, lam, altitude)
    sin_phi = np.sin(phi)
    radius = a / np.sqrt(1 - e2 * sin_phi**2)
    horizontal = (radius + altitude) * _coslat(phi)
    return (horizontal * np.cos(lam), horizontal * np.sin(lam),
            (radius * (1 - e2) + altitude) * sin_phi)


def ecef2geodetic(spheroid, X, Y, Z, angleUnit="degrees"):
    """Convert Earth-fixed coordinates to latitude, longitude and ellipsoidal height.

    Handles polar axes and spherical or oblate geodetic shapes. A genuine
    origin has undefined geodetic angles. Legacy ordering uses radians.

    Example: latitude, longitude, height = ecef2geodetic(wgs84Ellipsoid(), 6378137, 0, 0)
    """
    legacy = not isinstance(spheroid, dict)
    if legacy:
        spheroid, X, Y, Z, angleUnit = Z, spheroid, X, Y, "radians"
    a, e2 = _axes(spheroid, legacy=legacy)
    x, y, z = np.broadcast_arrays(*(_real(v, "Earth-fixed coordinate") for v in (X, Y, Z)))
    p = np.hypot(x, y)
    if np.any((p == 0) & (z == 0)):
        raise ValueError("Geodetic coordinates are undefined at the spheroid center")
    phi = np.arctan2(z, p * (1 - e2))
    for _ in range(128):
        sin_phi = np.sin(phi)
        radius = a / np.sqrt(1 - e2 * sin_phi**2)
        updated = np.arctan2(z + e2 * radius * sin_phi, p)
        if np.all(np.abs(updated - phi) < 8 * np.finfo(float).eps):
            phi = updated
            break
        phi = updated
    else:
        raise ValueError("Geodetic inverse did not converge for this interior point or spheroid")
    scale = _angle_scale(angleUnit)
    sin_phi = np.sin(phi)
    h = p * _coslat(phi) + z * sin_phi - a * np.sqrt(1 - e2 * sin_phi**2)
    return phi / scale, np.arctan2(y, x) / scale, h


def ecef2enuv(U, V, W, lat0, lon0, angleUnit="degrees"):
    """Rotate an Earth-fixed vector into local east, north and up components.

    Example: e, n, u = ecef2enuv(1, 2, 3, 0, 0)
    """
    phi, lam = _angles(lat0, lon0, angleUnit)
    x, y, z = (_real(v, "Vector component") for v in (U, V, W))
    x, y, z, phi, lam = np.broadcast_arrays(x, y, z, phi, lam)
    radial = x * np.cos(lam) + y * np.sin(lam)
    return (y * np.cos(lam) - x * np.sin(lam), z * _coslat(phi) - radial * np.sin(phi),
            z * np.sin(phi) + radial * _coslat(phi))


def enu2ecefv(uEast, vNorth, wUp, lat0, lon0, angleUnit="degrees"):
    """Rotate a local east, north, up vector into Earth-fixed components.

    Example: x, y, z = enu2ecefv(2, 3, 1, 0, 0)
    """
    phi, lam = _angles(lat0, lon0, angleUnit)
    e, n, u = (_real(v, "Vector component") for v in (uEast, vNorth, wUp))
    e, n, u, phi, lam = np.broadcast_arrays(e, n, u, phi, lam)
    radial = u * _coslat(phi) - n * np.sin(phi)
    return (radial * np.cos(lam) - e * np.sin(lam), radial * np.sin(lam) + e * np.cos(lam),
            u * np.sin(phi) + n * _coslat(phi))


def ecef2enu(X, Y, Z, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Translate and rotate an Earth-fixed point into the local ENU frame.

    Example: e, n, u = ecef2enu(6378137, 20, 30, 0, 0, 0, wgs84Ellipsoid())
    """
    origin = geodetic2ecef(spheroid, lat0, lon0, h0, angleUnit)
    offsets = (_real(v, "Earth-fixed point") - o for v, o in zip((X, Y, Z), origin))
    return ecef2enuv(*offsets, lat0, lon0, angleUnit)


def enu2ecef(xEast, yNorth, zUp, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Transform a local ENU point into Earth-fixed Cartesian coordinates.

    Example: x, y, z = enu2ecef(20, 30, 0, 0, 0, 0, wgs84Ellipsoid())
    """
    origin = geodetic2ecef(spheroid, lat0, lon0, h0, angleUnit)
    delta = enu2ecefv(xEast, yNorth, zUp, lat0, lon0, angleUnit)
    return tuple(o + d for o, d in zip(origin, delta))


def ecef2ned(X, Y, Z, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert an Earth-fixed position to local north, east and down coordinates.

    Example: n, e, d = ecef2ned(6378147, 20, 30, 0, 0, 0, wgs84Ellipsoid())
    """
    e, n, u = ecef2enu(X, Y, Z, lat0, lon0, h0, spheroid, angleUnit)
    return n, e, -u


def ned2ecef(xNorth, yEast, zDown, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert a local north-east-down point to Earth-fixed Cartesian coordinates.

    Example: x, y, z = ned2ecef(30, 20, -10, 0, 0, 0, wgs84Ellipsoid())
    """
    return enu2ecef(yEast, xNorth, -_real(zDown, "Down"), lat0, lon0, h0, spheroid, angleUnit)


def geodetic2enu(lat, lon, h, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert geodetic coordinates to a local east-north-up point.

    Example: e, n, u = geodetic2enu(0, 0, 150, 0, 0, 100, wgs84Ellipsoid())
    """
    xyz = geodetic2ecef(spheroid, lat, lon, h, angleUnit)
    return ecef2enu(*xyz, lat0, lon0, h0, spheroid, angleUnit)


def enu2geodetic(xEast, yNorth, zUp, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert local east-north-up coordinates to latitude, longitude and height.

    Example: lat, lon, h = enu2geodetic(20, 30, 40, 48, 11, 500, wgs84Ellipsoid())
    """
    xyz = enu2ecef(xEast, yNorth, zUp, lat0, lon0, h0, spheroid, angleUnit)
    return ecef2geodetic(spheroid, *xyz, angleUnit)


def geodetic2ned(lat, lon, h, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert geodetic coordinates to a local north-east-down point.

    Example: n, e, d = geodetic2ned(0, 0, 150, 0, 0, 100, wgs84Ellipsoid())
    """
    e, n, u = geodetic2enu(lat, lon, h, lat0, lon0, h0, spheroid, angleUnit)
    return n, e, -u


def ned2geodetic(xNorth, yEast, zDown, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Convert local north-east-down coordinates to latitude, longitude and height.

    Example: lat, lon, h = ned2geodetic(20, 30, -40, 48, 11, 500, wgs84Ellipsoid())
    """
    return enu2geodetic(yEast, xNorth, -_real(zDown, "Down"), lat0, lon0, h0, spheroid, angleUnit)


def enu2aer(xEast, yNorth, zUp, angleUnit="degrees"):
    """Return clockwise azimuth from north, elevation, and slant range from ENU.

    Example: az, el, distance = enu2aer(1, 1, 0)
    """
    scale = _angle_scale(angleUnit)
    e, n, u = np.broadcast_arrays(*(_real(v, "Local coordinate") for v in (xEast, yNorth, zUp)))
    horizontal = np.hypot(e, n)
    az = np.mod(np.arctan2(e, n) / scale, (2 * np.pi) / scale)
    return az, np.arctan2(u, horizontal) / scale, np.hypot(horizontal, u)


def aer2enu(az, elev, slantRange, angleUnit="degrees"):
    """Convert local azimuth, elevation and slant range to east, north and up.

    Example: e, n, u = aer2enu(90, 0, 100)
    """
    scale = _angle_scale(angleUnit)
    azimuth = _real(az, "Azimuth") * scale
    elevation = _real(elev, "Elevation") * scale
    distance = _real(slantRange, "Slant range")
    azimuth, elevation, distance = np.broadcast_arrays(azimuth, elevation, distance)
    if np.any(distance < 0) or np.any(np.abs(elevation) > np.pi / 2):
        raise ValueError("Supply nonnegative range and elevation between -90 and 90 degrees")
    horizontal = distance * _coslat(elevation)
    return horizontal * np.sin(azimuth), horizontal * np.cos(azimuth), distance * np.sin(elevation)


def ned2aer(xNorth, yEast, zDown, angleUnit="degrees"):
    """Convert local NED to clockwise azimuth, elevation and slant range.

    Example: az, el, distance = ned2aer(0, 100, 0)
    """
    return enu2aer(yEast, xNorth, -_real(zDown, "Down"), angleUnit)


def aer2ned(az, elev, slantRange, angleUnit="degrees"):
    """Convert local azimuth, elevation and range to north, east and down.

    Example: n, e, d = aer2ned(0, 90, 10)
    """
    e, n, u = aer2enu(az, elev, slantRange, angleUnit)
    return n, e, -u


def geodetic2aer(lat, lon, h, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Find local azimuth, elevation and range to a geodetic position.

    Example: az, el, distance = geodetic2aer(0, 0, 150, 0, 0, 100, wgs84Ellipsoid())
    """
    local = geodetic2enu(lat, lon, h, lat0, lon0, h0, spheroid, angleUnit)
    return enu2aer(*local, angleUnit)


def aer2geodetic(az, elev, slantRange, lat0, lon0, h0, spheroid, angleUnit="degrees"):
    """Find a geodetic position from a local azimuth, elevation and range.

    Example: lat, lon, h = aer2geodetic(90, 30, 50, 48, 11, 500, wgs84Ellipsoid())
    """
    local = aer2enu(az, elev, slantRange, angleUnit)
    return enu2geodetic(*local, lat0, lon0, h0, spheroid, angleUnit)


def ecefOffset(spheroid, lat1, lon1, h1, lat2, lon2, h2, angleUnit="degrees"):
    """Return the Earth-fixed Cartesian displacement from point 1 to point 2.

    Example: dx, dy, dz = ecefOffset(wgs84Ellipsoid(), 0, 0, 50, 0, 0, 80)
    """
    first = geodetic2ecef(spheroid, lat1, lon1, h1, angleUnit)
    second = geodetic2ecef(spheroid, lat2, lon2, h2, angleUnit)
    return tuple(b - a for a, b in zip(first, second))
