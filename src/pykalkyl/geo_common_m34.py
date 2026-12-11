"""Shared helpers for the M34 geodesy, projection, terrain and space-frame commands."""

import numpy as np

from .geo_common_m32 import real, scalar, shaped  # noqa: F401  (re-exported for the M34 modules)

EARTH_RADIUS = 6371000.0


def angle_factor(units):
    """Radians per unit for 'degrees' or 'radians' (case-insensitive prefix)."""
    if not isinstance(units, str):
        raise ValueError("units must be 'degrees' or 'radians'")
    key = units.lower()
    if key.startswith("deg"):
        return np.pi / 180.0
    if key.startswith("rad"):
        return 1.0
    raise ValueError("units must be 'degrees' or 'radians'")


def wrap_pi(angle):
    """Wrap radians to [-pi, pi)."""
    return np.mod(np.asarray(angle, dtype=float) + np.pi, 2 * np.pi) - np.pi


def unit_vector(lat, lon):
    """Cartesian unit vectors (last axis x, y, z) for latitude/longitude in radians."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat) + 0 * lon], axis=-1)


def vector_to_latlon(vec):
    vec = np.asarray(vec, dtype=float)
    return np.arctan2(vec[..., 2], np.hypot(vec[..., 0], vec[..., 1])), np.arctan2(vec[..., 1], vec[..., 0])


def tangent_vector(lat, lon, az):
    """Unit tangent (north-east frame) at a point heading along azimuth az (radians, clockwise from north)."""
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat) + 0 * lon], axis=-1)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lat + 0 * lon], axis=-1)
    return np.cos(az)[..., None] * north + np.sin(az)[..., None] * east


def normalize(vec, axis=-1):
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return vec / norm


def sphere_only(ellipsoid):
    if ellipsoid is not None and not (isinstance(ellipsoid, (list, tuple, np.ndarray)) and len(ellipsoid) == 0):
        raise ValueError("Only the unit sphere is supported here; leave ellipsoid empty")


def positive_count(value, name="npts", minimum=2):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or value != int(value) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def flat_floats(value, name, size=None):
    arr = real(value, name).ravel()
    if size is not None and arr.size != size:
        raise ValueError(f"{name} must have {size} elements")
    return arr


def real_nan_array(value, name="Input"):
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf" or np.any(np.isinf(arr.astype(float))):
        raise ValueError(f"{name} must contain real numbers")
    return arr.astype(float)


def refvec(R):
    """Validate a raster reference vector [cells per degree, north latitude, west longitude]."""
    vec = np.asarray(R)
    if vec.dtype.kind not in "biuf" or vec.size != 3 or not np.all(np.isfinite(vec.astype(float))):
        raise ValueError("R must be a reference vector [cells per degree, north latitude, west longitude]")
    vec = vec.astype(float).ravel()
    if vec[0] <= 0:
        raise ValueError("The cell density in R must be positive")
    if abs(vec[1]) > 90:
        raise ValueError("The north latitude in R must lie within +-90 degrees")
    return vec


def grid2d(Z, name="Z"):
    arr = np.asarray(Z)
    if arr.dtype.kind not in "biuf" or arr.ndim != 2 or min(arr.shape) < 1:
        raise ValueError(f"{name} must be a nonempty real matrix")
    return arr.astype(float)


def grid_axes(shape, R):
    """Cell-centre latitudes (north to south) and longitudes (west to east) in degrees for a raster."""
    cpd, north, west = R
    rows, cols = shape
    lats = north - (np.arange(rows) + 0.5) / cpd
    lons = west + (np.arange(cols) + 0.5) / cpd
    return lats, lons


def great_circle_points(lat0, lon0, az, arc):
    """Spherical direct problem on arrays of radians; returns (lat, lon)."""
    sin_lat = np.sin(lat0) * np.cos(arc) + np.cos(lat0) * np.sin(arc) * np.cos(az)
    lat = np.arcsin(np.clip(sin_lat, -1, 1))
    lon = lon0 + np.arctan2(np.sin(az) * np.sin(arc) * np.cos(lat0), np.cos(arc) - np.sin(lat0) * sin_lat)
    return lat, lon
