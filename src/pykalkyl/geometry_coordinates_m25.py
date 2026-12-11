"""Coordinates, polygon area, and planar predicates."""

import numpy as np

from .catalog import _working_array


def _real(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{label} must be real numeric data")
    return array if array.dtype.kind == "f" else array.astype(float)


def _two_outputs(value, extra, nargout):
    if nargout == 1:
        return value
    if nargout == 2:
        return value, extra
    raise ValueError("Select one or two outputs")


def cart2pol(x, y, z=None):
    """Convert Cartesian coordinates to polar angle in radians and radius, with optional height.

    Example: theta, rho = cart2pol([1, 0], [0, 2])
    """
    x, y, *height = np.broadcast_arrays(*[_real(value, "Coordinate")
                                         for value in ((x, y) if z is None else (x, y, z))])
    return np.arctan2(y, x), np.hypot(x, y), *height


def pol2cart(theta, rho, z=None):
    """Convert polar angle in radians and radius to Cartesian coordinates, with optional height.

    Example: x, y, z = pol2cart([0, 1.5707963267948966], [1, 2], 5)
    """
    theta, rho, *height = np.broadcast_arrays(*[_real(value, "Coordinate")
                                               for value in ((theta, rho) if z is None else (theta, rho, z))])
    return rho * np.cos(theta), rho * np.sin(theta), *height


def cart2sph(x, y, z):
    """Return azimuth, elevation above the xy-plane, and radius from Cartesian coordinates.

    Example: azimuth, elevation, radius = cart2sph([1, 2], [0, 0], [1, 2])
    """
    x, y, z = np.broadcast_arrays(*[_real(value, "Coordinate") for value in (x, y, z)])
    horizontal = np.hypot(x, y)
    return np.arctan2(y, x), np.arctan2(z, horizontal), np.hypot(horizontal, z)


def sph2cart(azimuth, elevation, r):
    """Convert azimuth and elevation in radians and radius to Cartesian components.

    Example: x, y, z = sph2cart(0, 0.7853981633974483, 2)
    """
    azimuth, elevation, radius = np.broadcast_arrays(
        *[_real(value, "Spherical coordinate") for value in (azimuth, elevation, r)])
    horizontal = radius * np.cos(elevation)
    return horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), radius * np.sin(elevation)


def _rectangles(value):
    array = np.atleast_2d(_real(value, "Rectangles"))
    if array.shape == (1, 0):
        array = array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all() or np.any(array[:, 2:] < 0):
        raise ValueError("Specify finite rectangle rows [x, y, width, height] with nonnegative sizes")
    return array


def rectint(a, b):
    """Return each intersection area between two sets of [x,y,width,height] rectangles.

    Example: rectint([[0, 0, 2, 3], [3, 3, 1, 1]], [1, 1, 3, 2])
    """
    a, b = _rectangles(a), _rectangles(b)
    start = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum((a[:, :2] + a[:, 2:])[:, None, :], (b[:, :2] + b[:, 2:])[None, :, :])
    return np.prod(np.maximum(0, end - start), axis=-1)


def polyarea(x, y, dim=None):
    """Compute polygon areas along a 1-based sample dimension using the shoelace formula.

    The first nonsingleton dimension is the default. The closing edge is implicit.

    Example: polyarea([0, 3, 3, 0], [0, 0, 2, 2])
    """
    x, y = _real(x, "X coordinates"), _real(y, "Y coordinates")
    if x.shape != y.shape:
        raise ValueError("Vertex coordinates must have the same shape")
    original, x, axis = _working_array(x, dim)
    _, y, _ = _working_array(y, dim)
    if axis >= x.ndim:
        return np.zeros_like(original)[()]
    if x.shape[axis]:
        # Subtract a local origin to avoid losing area when coordinates have a large shared offset.
        x = x - np.take(x, [0], axis=axis)
        y = y - np.take(y, [0], axis=axis)
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis) - y * np.roll(x, -1, axis),
                               axis=axis, keepdims=True))
    if original.ndim >= 2:
        return area
    return area[0, 0] if area.size == 1 else area.reshape(original.shape)


def _polygon_segments(x, y):
    x, y = (np.asarray(_real(value, "Polygon coordinates"), dtype=float) for value in (x, y))
    if x.ndim > 2 or y.ndim > 2 or any(value.ndim == 2 and 1 not in value.shape for value in (x, y)):
        raise ValueError("Polygon coordinates must be vectors")
    x, y = x.ravel(), y.ravel()
    if len(x) != len(y) or not np.array_equal(np.isnan(x), np.isnan(y)) or np.isinf(x).any() or np.isinf(y).any():
        raise ValueError("Supply paired finite vertices and matching NaN separators")
    points = np.column_stack([x, y])
    for loop in np.split(points, np.flatnonzero(np.isnan(x))):
        loop = loop[~np.isnan(loop[:, 0])]
        if len(loop):
            yield loop, np.roll(loop, -1, axis=0)


def inpolygon(xq, yq, xv, yv, *, nargout=1):
    """Test whether queries are inside or on a planar polygon, optionally returning its boundary mask.

    Separate disjoint or nested loops with paired NaNs. Orient holes opposite to outer loops.

    Example: inpolygon([0, 0.5, 2], [0.5, 0.5, 0.5], [0, 1, 1, 0], [0, 0, 1, 1], nargout=2)
    """
    xq, yq = np.broadcast_arrays(_real(xq, "Query coordinates"), _real(yq, "Query coordinates"))
    winding = np.zeros(xq.shape, dtype=np.intp)
    on = np.zeros(xq.shape, dtype=bool)
    eps = 8 * np.finfo(float).eps
    for starts, ends in _polygon_segments(xv, yv):
        for (ax, ay), (bx, by) in zip(starts, ends):
            dx, dy = bx - ax, by - ay
            with np.errstate(invalid="ignore"):
                px, py = xq - ax, yq - ay
                length = np.hypot(dx, dy)
                if length == 0:
                    on |= (px == 0) & (py == 0)
                    continue
                tx, ty = dx / length, dy / length
                cross = tx * py - ty * px
                dot = tx * px + ty * py
                on |= (np.abs(cross) <= eps * length) & (dot >= -eps * length) & (dot <= (1 + eps) * length)
                winding += (ay <= yq) & (by > yq) & (cross > 0)
                winding -= (ay > yq) & (by <= yq) & (cross < 0)
    return _two_outputs((winding != 0) | on, on, nargout)
