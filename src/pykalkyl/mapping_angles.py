"""Angle and distance conversions and spherical geodesy."""

import numpy as np

from .bit_conversions import _flag
from .mapping_geodesy import _SPHERES, _unit
from .optimization import _positive_scalar


_METERS_PER_UNIT = {"km": 1000., "nm": 1852., "sm": 1609.344}
_RADIANS_PER_UNIT = {"deg": np.pi / 180, "rad": 1.}


def _real_array(value):
    result = np.asarray(value)
    if result.dtype.kind not in "iuf":
        raise ValueError("Supply real numeric values")
    return result.astype(np.float64, copy=False)


def _arc_scale(unit, radius):
    if isinstance(radius, str):
        if radius.casefold() not in _SPHERES:
            raise ValueError("Supply a positive radius, 'earth' or 'moon'")
        return _SPHERES[radius.casefold()] / _METERS_PER_UNIT[unit]
    return _positive_scalar(radius, "Radius")


def _distance_units(value, source, target, radius=None):
    data = _real_array(value)
    if source in _METERS_PER_UNIT and target in _METERS_PER_UNIT:
        return data * (_METERS_PER_UNIT[source] / _METERS_PER_UNIT[target])
    if source in _RADIANS_PER_UNIT:
        return data * (_RADIANS_PER_UNIT[source] * _arc_scale(target, radius))
    return data / (_RADIANS_PER_UNIT[target] * _arc_scale(source, radius))


def earthRadius(lengthUnit="meter"):
    """Return Earth's mean radius in a supported length unit.

    Example: earthRadius('km')
    """
    _, scale = _unit(lengthUnit, "meter")
    return _SPHERES["earth"] / scale


def _wrap(value, half, centered):
    data = _real_array(value)
    # Reduce before shifting to avoid losing the offset on very large values.
    with np.errstate(invalid="ignore"):
        reduced = np.remainder(data, 2 * half)
    if centered:
        shifted = np.where(reduced > half, reduced - 2 * half, reduced)
        return np.where((reduced == half) & (data < 0), -half, shifted)
    return np.where((reduced == 0) & (data > 0), 2 * half, reduced)


def wrapTo180(lon):
    """Wrap angles to [-180, 180], preserving the sign at odd half turns.

    Example: wrapTo180([-540, -181, 180, 181, 540])
    """
    return _wrap(lon, 180., True)


def wrapTo360(lon):
    """Wrap angles to [0, 360], retaining 360 for positive full turns.

    Example: wrapTo360([-10, 0, 360, 390])
    """
    return _wrap(lon, 180., False)


def wrapToPi(lon):
    """Wrap radians to [-pi, pi], preserving the sign at odd half turns.

    Example: wrapToPi([-4, 0, 4])
    """
    return _wrap(lon, np.pi, True)


def wrapTo2Pi(lon):
    """Wrap radians to [0, 2*pi], retaining 2*pi for positive full turns.

    Example: wrapTo2Pi([-1, 0, 7])
    """
    return _wrap(lon, np.pi, False)


def _bounded(value, limit, label, *, right_closed=False):
    data = _real_array(value)
    upper = data <= limit if right_closed else data < limit
    if np.any(~((data >= 0) & upper)):
        raise ValueError(f"{label} is outside its supported range")
    return data


def axes2ecc(semimajor, semiminor):
    """Return eccentricity for positive semiaxes of an oblate spheroid.

    Example: axes2ecc(6378137, 6356752)
    """
    a, b = _real_array(semimajor), _real_array(semiminor)
    if np.any(~((b > 0) & (a >= b) & np.isfinite(a))):
        raise ValueError("Supply positive semiaxes with semiminor <= semimajor")
    ratio = b / a
    return np.sqrt(((a - b) / a) * (1 + ratio))


def ecc2flat(ecc):
    """Convert first eccentricity to flattening.

    Example: ecc2flat(.08181919)
    """
    e = _bounded(ecc, 1, "Eccentricity", right_closed=True)
    return e**2 / (1 + np.sqrt((1 - e) * (1 + e)))


def flat2ecc(flat):
    """Convert flattening to first eccentricity.

    Example: flat2ecc(1/298.257223563)
    """
    f = _bounded(flat, 1, "Flattening", right_closed=True)
    return np.sqrt(f * (2 - f))


def ecc2n(ecc):
    """Convert first eccentricity to third flattening (the n parameter).

    Example: ecc2n(.08181919)
    """
    flat = ecc2flat(ecc)
    return flat / (2 - flat)


def n2ecc(n):
    """Convert third flattening to first eccentricity.

    Example: n2ecc(.00167922)
    """
    value = _bounded(n, 1, "Third flattening", right_closed=True)
    return 2 * np.sqrt(value) / (1 + value)


def _angle_scale(units):
    if isinstance(units, str) and units.casefold() in ("degrees", "radians"):
        return np.pi / 180 if units.casefold() == "degrees" else 1.
    raise ValueError("Angle units must be 'degrees' or 'radians'")


def _latitude(angle, factor, exponent, units):
    scale = _angle_scale(units)
    latitude = _real_array(angle) * scale
    flat = _bounded(factor, 1, "Flattening")
    if np.any(abs(latitude) > np.pi / 2):
        raise ValueError("Latitude must be between the poles")
    a, b = np.sin(latitude), np.cos(latitude)
    ratio = (1 - flat)**abs(exponent)
    if exponent > 0:
        a = a * ratio
    else:
        b = b * ratio
    result = np.arctan2(a, b)
    return np.where(abs(latitude) == np.pi / 2, latitude, result) / scale


def geocentricLatitude(phi, F, angleUnit="degrees"):
    """Convert geodetic surface latitude to geocentric latitude.

    Example: geocentricLatitude(45, 1/298.257223563)
    """
    return _latitude(phi, F, 2, angleUnit)


def geodeticLatitudeFromGeocentric(psi, F, angleUnit="degrees"):
    """Convert geocentric surface latitude to geodetic latitude.

    Example: geodeticLatitudeFromGeocentric(44.8, 1/298.257223563)
    """
    return _latitude(psi, F, -2, angleUnit)


def parametricLatitude(phi, F, angleUnit="degrees"):
    """Convert geodetic latitude to reduced (parametric) latitude.

    Example: parametricLatitude(45, 1/298.257223563)
    """
    return _latitude(phi, F, 1, angleUnit)


def geodeticLatitudeFromParametric(beta, F, angleUnit="degrees"):
    """Convert reduced (parametric) latitude to geodetic latitude.

    Example: geodeticLatitudeFromParametric(44.9, 1/298.257223563)
    """
    return _latitude(beta, F, -1, angleUnit)


def _sexagesimal(angles, with_seconds):
    data = _real_array(angles)
    if data.ndim > 1 and (data.ndim != 2 or 1 not in data.shape):
        raise ValueError("Supply a vector of decimal degrees")
    data = data.ravel()
    if not np.all(np.isfinite(data)):
        raise ValueError("Angles must be finite")
    degrees = np.floor(abs(data))
    minutes = (abs(data) - degrees) * 60
    fields = [degrees, minutes]
    if with_seconds:
        fields = [degrees, np.floor(minutes), (minutes - np.floor(minutes)) * 60]
    result = np.column_stack(fields)
    first = (result != 0).argmax(axis=1)
    result[np.arange(len(result)), first] *= np.copysign(1, data)
    return result


def _decimal(angles, columns):
    data = np.atleast_2d(_real_array(angles))
    if data.ndim != 2 or data.shape[1] != columns or not np.all(np.isfinite(data)):
        raise ValueError(f"Supply angle rows with {columns} finite components")
    first = np.argmax(data != 0, axis=1)
    indices = np.arange(len(data))
    sign = np.copysign(1, data[indices, first])
    magnitude = abs(data)
    following = np.arange(columns) > first[:, None]
    if (np.any(following & (data < 0)) or np.any(magnitude[:, 1:] >= 60)
            or np.any(np.floor(magnitude[:, :-1]) != magnitude[:, :-1])):
        raise ValueError("Only the first nonzero component may be negative")
    return ((magnitude @ ((1 / 60) ** np.arange(columns))) * sign)[:, None]


def degrees2dm(angleInDegrees):
    """Convert decimal degrees to signed degree-minute rows.

    Example: degrees2dm([-0.5, 20.3])
    """
    return _sexagesimal(angleInDegrees, False)


def degrees2dms(angleInDegrees):
    """Convert decimal degrees to signed degree-minute-second rows.

    Example: degrees2dms([-.001, -30.25, 82.04])
    """
    return _sexagesimal(angleInDegrees, True)


def dm2degrees(DM):
    """Convert degree-minute rows to a column of decimal degrees.

    Example: dm2degrees([[0, -30], [20, 18]])
    """
    return _decimal(DM, 2)


def dms2degrees(DMS):
    """Convert degree-minute-second rows to a column of decimal degrees.

    Example: dms2degrees([[0, 0, -3.6], [-30, 15, 0]])
    """
    return _decimal(DMS, 3)


def _geo_inputs(scale, *coordinates):
    values = [_real_array(value) * scale for value in coordinates]
    if any(np.any(abs(value) > np.pi / 2) for value in values[::2]):
        raise ValueError("Latitude must be between the poles")
    return values


def antipode(lat, lon, units="degrees"):
    """Return the antipodal latitude and longitude in degrees or radians.

    Example: antipode(30, 45)
    """
    scale = _angle_scale(units)
    latitude, longitude = _geo_inputs(scale, lat, lon)
    latitude, longitude = np.broadcast_arrays(latitude, longitude)
    return -latitude / scale, _wrap(longitude + np.pi, np.pi, True) / scale


def _sphere_inverse(lat1, lon1, lat2, lon2, units):
    scale = _angle_scale(units)
    start, west, end, east = _geo_inputs(scale, lat1, lon1, lat2, lon2)
    delta = _wrap(east - west, np.pi, True)
    # Tangent components use the half-angle identity near coincident points.
    easting = np.sin(delta) * np.cos(end)
    northing = np.sin(end - start) + 2 * np.sin(start) * np.cos(end) * np.sin(delta / 2)**2
    dot = np.sin(start) * np.sin(end) + np.cos(start) * np.cos(end) * np.cos(delta)
    arc = np.arctan2(np.hypot(easting, northing), dot) / scale
    bearing = np.mod(np.arctan2(easting, northing), 2 * np.pi) / scale
    return arc, bearing


def distance(lat1, lon1, lat2, lon2, units="degrees", *, return_azimuth=False):
    """Return great-circle angular distance with an optional initial azimuth.

    Supply four numerical coordinate arrays in degrees or radians.

    Example: distance(0, 0, 0, 90, return_azimuth=True)
    """
    arc, bearing = _sphere_inverse(lat1, lon1, lat2, lon2, units)
    return (arc, bearing) if _flag(return_azimuth, "return_azimuth") else arc


def azimuth(lat1, lon1, lat2, lon2, units="degrees"):
    """Return the clockwise initial bearing along the great circle.

    Example: azimuth(0, 0, 45, 45)
    """
    return _sphere_inverse(lat1, lon1, lat2, lon2, units)[1]


def reckon(lat1, lon1, arclen, az, units="degrees"):
    """Find latitude and longitude from a spherical range and initial bearing.

    Coordinates, angular range and bearing use degrees by default.

    Example: reckon(0, 0, 90, 90)
    """
    scale = _angle_scale(units)
    start, longitude = _geo_inputs(scale, lat1, lon1)
    arc, bearing = _real_array(arclen) * scale, _real_array(az) * scale
    horizontal = np.cos(start) * np.cos(arc) - np.sin(start) * np.sin(arc) * np.cos(bearing)
    east = np.sin(arc) * np.sin(bearing)
    vertical = np.sin(start) * np.cos(arc) + np.cos(start) * np.sin(arc) * np.cos(bearing)
    latitude = np.arctan2(vertical, np.hypot(horizontal, east))
    longitude = _wrap(longitude + np.arctan2(east, horizontal), np.pi, True)
    return latitude / scale, longitude / scale


def deg2km(deg, radius="earth"):
    """Convert distances from degrees to kilometers.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: deg2km(10)
    """
    return _distance_units(deg, "deg", "km", radius)


def deg2nm(deg, radius="earth"):
    """Convert distances from degrees to nautical miles.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: deg2nm(10)
    """
    return _distance_units(deg, "deg", "nm", radius)


def deg2sm(deg, radius="earth"):
    """Convert distances from degrees to statute miles.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: deg2sm(10)
    """
    return _distance_units(deg, "deg", "sm", radius)


def km2deg(km, radius="earth"):
    """Convert distances from kilometers to degrees.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: km2deg(10)
    """
    return _distance_units(km, "km", "deg", radius)


def km2nm(km):
    """Convert distances from kilometers to nautical miles.

    Example: km2nm(10)
    """
    return _distance_units(km, "km", "nm")


def km2rad(km, radius="earth"):
    """Convert distances from kilometers to radians.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: km2rad(10)
    """
    return _distance_units(km, "km", "rad", radius)


def km2sm(km):
    """Convert distances from kilometers to statute miles.

    Example: km2sm(10)
    """
    return _distance_units(km, "km", "sm")


def nm2deg(nm, radius="earth"):
    """Convert distances from nautical miles to degrees.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: nm2deg(10)
    """
    return _distance_units(nm, "nm", "deg", radius)


def nm2km(nm):
    """Convert distances from nautical miles to kilometers.

    Example: nm2km(10)
    """
    return _distance_units(nm, "nm", "km")


def nm2rad(nm, radius="earth"):
    """Convert distances from nautical miles to radians.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: nm2rad(10)
    """
    return _distance_units(nm, "nm", "rad", radius)


def nm2sm(nm):
    """Convert distances from nautical miles to statute miles.

    Example: nm2sm(10)
    """
    return _distance_units(nm, "nm", "sm")


def rad2km(rad, radius="earth"):
    """Convert distances from radians to kilometers.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: rad2km(10)
    """
    return _distance_units(rad, "rad", "km", radius)


def rad2nm(rad, radius="earth"):
    """Convert distances from radians to nautical miles.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: rad2nm(10)
    """
    return _distance_units(rad, "rad", "nm", radius)


def rad2sm(rad, radius="earth"):
    """Convert distances from radians to statute miles.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: rad2sm(10)
    """
    return _distance_units(rad, "rad", "sm", radius)


def sm2deg(sm, radius="earth"):
    """Convert distances from statute miles to degrees.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: sm2deg(10)
    """
    return _distance_units(sm, "sm", "deg", radius)


def sm2km(sm):
    """Convert distances from statute miles to kilometers.

    Example: sm2km(10)
    """
    return _distance_units(sm, "sm", "km")


def sm2nm(sm):
    """Convert distances from statute miles to nautical miles.

    Example: sm2nm(10)
    """
    return _distance_units(sm, "sm", "nm")


def sm2rad(sm, radius="earth"):
    """Convert distances from statute miles to radians.

    Radius is in the linear unit. Named spheres are Earth and Moon.

    Example: sm2rad(10)
    """
    return _distance_units(sm, "sm", "rad", radius)
