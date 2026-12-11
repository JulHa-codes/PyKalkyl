"""Ellipsoid axes, parallel departure, geographic quadrangle operations and angle-string parsing (M32)."""

import re

import numpy as np

from .finance_map_m28 import _angle_scale, _ellipsoid
from .geo_common_m32 import real, scalar, shaped


def _wrap180(angle):
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return np.where((wrapped == -180.0) & (angle > 0), 180.0, wrapped)


def departure(long1, long2, lat, ellipsoid=None, units="degrees"):
    """Length of the parallel-circle arc between two meridians at a latitude.

    Longitudes are wrapped to [-180, 180] first; the result keeps the sign of the longitude difference. With
    no ellipsoid the result is an angle in the chosen units (sphere of unit radius), otherwise a length in
    the ellipsoid's units.

    Example: departure(10, 20, 60)
    """
    k = _angle_scale(units)
    half = np.pi if k == 1.0 else 180.0
    lon1, lon2, phi = np.broadcast_arrays(real(long1, "long1"), real(long2, "long2"), real(lat, "lat"))
    full = 2 * half
    wrapped1 = (lon1 + half) % full - half
    wrapped2 = (lon2 + half) % full - half
    if np.any(np.abs(phi) > half / 2 + 1e-12):
        raise ValueError("Latitudes must lie within +-90 degrees")
    radians = phi * k
    delta = (wrapped2 - wrapped1) * k
    if ellipsoid is None:
        return shaped(delta * np.cos(radians) / k)
    a, e = _ellipsoid(ellipsoid)
    return shaped(delta * a * np.cos(radians) / np.sqrt(1 - e * e * np.sin(radians) ** 2))


def majaxis(semiminor, ecc):
    """Semimajor axis from a semiminor axis and eccentricity, a = b / sqrt(1 - e^2).

    Example: majaxis(6356752.314245, 0.0818191908426)
    """
    b, e = np.broadcast_arrays(real(semiminor, "semiminor"), real(ecc, "ecc"))
    if np.any(b <= 0) or np.any((e < 0) | (e >= 1)):
        raise ValueError("Use a positive axis and an eccentricity in [0, 1)")
    return shaped(b / np.sqrt(1 - e * e))


def minaxis(semimajor, ecc):
    """Semiminor axis from a semimajor axis and eccentricity, b = a * sqrt(1 - e^2).

    Example: minaxis(6378137, 0.0818191908426)
    """
    a, e = np.broadcast_arrays(real(semimajor, "semimajor"), real(ecc, "ecc"))
    if np.any(a <= 0) or np.any((e < 0) | (e >= 1)):
        raise ValueError("Use a positive axis and an eccentricity in [0, 1)")
    return shaped(a * np.sqrt(1 - e * e))


def _limits(value, name):
    arr = real(value, name).ravel()
    if arr.size != 2:
        raise ValueError(f"{name} must have two elements")
    return arr


def bufgeoquad(latlim, lonlim, latbuf, lonbuf):
    """Grow a latitude/longitude quadrangle by buffers in degrees; returns (latlim, lonlim).

    Latitude is clipped at +-90; a longitude span of 360 degrees or more becomes [-180, 180], otherwise both
    edges are wrapped to [-180, 180].

    Example: bufgeoquad([10, 20], [170, 175], 1, 10)
    """
    lat, lon = _limits(latlim, "latlim"), _limits(lonlim, "lonlim")
    dlat, dlon = scalar(latbuf, "latbuf"), scalar(lonbuf, "lonbuf")
    if dlat < 0 or dlon < 0 or lat[0] > lat[1] or abs(lat).max() > 90:
        raise ValueError("Buffers must be nonnegative and latlim must be ordered within +-90")
    new_lat = np.array([max(lat[0] - dlat, -90.0), min(lat[1] + dlat, 90.0)])
    span = (lon[1] - lon[0]) % 360.0 if lon[1] != lon[0] + 360 else 360.0
    if span + 2 * dlon >= 360.0:
        return new_lat, np.array([-180.0, 180.0])
    return new_lat, np.asarray(_wrap180(np.array([lon[0] - dlon, lon[1] + dlon])))


def intersectgeoquad(latlim1, lonlim1, latlim2, lonlim2):
    """Overlap of two latitude/longitude quadrangles; returns (latlim, lonlim), empty arrays if disjoint.

    Longitude intervals run eastward from the first to the second limit. An overlap that splits into two
    separate pieces is rejected.

    Example: intersectgeoquad([0, 10], [170, -170], [5, 20], [175, -175])
    """
    la, lb = _limits(latlim1, "latlim1"), _limits(latlim2, "latlim2")
    oa, ob = _limits(lonlim1, "lonlim1"), _limits(lonlim2, "lonlim2")
    lo, hi = max(la[0], lb[0]), min(la[1], lb[1])
    if la[0] > la[1] or lb[0] > lb[1]:
        raise ValueError("Latitude limits must be ordered")
    empty = (np.array([]), np.array([]))
    if lo > hi:
        return empty

    def interval(limits):
        span = (limits[1] - limits[0]) % 360.0
        return limits[0] % 360.0, 360.0 if (span == 0 and limits[1] != limits[0]) else span

    wa, sa = interval(oa)
    wb, sb = interval(ob)
    pieces = []
    for shift in (-360.0, 0.0, 360.0):
        start = max(wa, wb + shift)
        stop = min(wa + sa, wb + shift + sb)
        if start < stop or (start == stop and sa and sb):
            pieces.append((start, stop))
    if not pieces:
        return empty
    if len(pieces) > 1:
        raise ValueError("The overlap consists of two separate longitude pieces")
    start, stop = pieces[0]
    if stop - start >= 360.0:
        return np.array([lo, hi]), np.array([-180.0, 180.0])
    return np.array([lo, hi]), np.asarray(_wrap180(np.array([start, stop])))


_ANGLE = re.compile(
    r"^\s*([+-]?)\s*(\d+(?:\.\d+)?)\s*(?:[°d:\s]\s*(\d+(?:\.\d+)?)\s*(?:['′m:\s]\s*(\d+(?:\.\d+)?)\s*(?:[\"″s])?)?)?"
    r"\s*(?:['′m]?\s*[\"″s]?)\s*([NSEWnsew]?)\s*$")


def _parse_angle(text):
    cleaned = text.replace("''", '"').replace("º", "°")
    match = _ANGLE.match(cleaned)
    if not match:
        raise ValueError(f"Cannot read '{text}' as an angle such as 45d30m15sN or 45 30 15 S")
    sign, deg, minute, second, hemi = match.groups()
    value = float(deg) + (float(minute) / 60 if minute else 0) + (float(second) / 3600 if second else 0)
    if minute and float(minute) >= 60 or second and float(second) >= 60:
        raise ValueError("Minutes and seconds must be below 60")
    negative = sign == "-"
    if hemi:
        if sign:
            raise ValueError("Use either a sign or a hemisphere letter")
        negative = hemi.upper() in "SW"
    return -value if negative else value


def str2angle(text):
    """Parse degree-minute-second text (e.g. 45d30m15sN, 45 30 15 S, 12.5W) into signed decimal degrees.

    Hemisphere letters S and W make the result negative; accepts one string or a list of strings.

    Example: str2angle("45d30m15sS")
    """
    if isinstance(text, str):
        return _parse_angle(text)
    items = np.asarray(text, dtype=object)
    if items.dtype.kind not in "OU" or not all(isinstance(v, str) for v in items.ravel()):
        raise ValueError("Supply a string or a list of strings")
    return shaped(np.array([_parse_angle(v) for v in items.ravel()]).reshape(items.shape))


def numeric_map_m32():
    return (departure, majaxis, minaxis, bufgeoquad, intersectgeoquad, str2angle)
