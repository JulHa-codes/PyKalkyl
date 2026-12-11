"""Passive aerospace frame rotations and scalar-first quaternion algebra."""

import numpy as np

from .catalog import _integer
from .robotics_transforms import (
    _euler_angles, _euler_rotation, _layout, _orthogonal, _quaternion_rotation, _real, _rows,
    _stack, _unit,
)


def _columns(*values):
    columns = []
    for value in values:
        data = _real(value, "Angle or exponent")
        if data.ndim > 2 or (data.ndim == 2 and 1 not in data.shape):
            raise ValueError("Supply scalars or vectors")
        columns.append(data.ravel())
    return np.broadcast_arrays(*columns)


def _angles(first, second, third, sequence):
    return _euler_rotation(np.column_stack(_columns(first, second, third)), sequence.upper())


def _euler_outputs(rotation, sequence, nargout):
    count = _integer(nargout, 1, "Output count")
    if count > 3:
        raise ValueError("Request up to three angle columns")
    values = _euler_angles(rotation, sequence.upper(), False)
    return values[:, :1] if count == 1 else tuple(values[:, index:index + 1] for index in range(count))


def _from_dcm(dcm, tolerance):
    from scipy.spatial.transform import Rotation

    matrix = _stack(dcm, (3,), "Direction cosine matrix")
    threshold = _real(tolerance, "Tolerance")
    if threshold.ndim or threshold <= 0:
        raise ValueError("Tolerance must be a positive scalar")
    if threshold == 1e-6:
        _orthogonal(matrix)
    elif (not np.allclose(matrix @ matrix.swapaxes(-1, -2), np.eye(3), rtol=0, atol=threshold)
          or not np.allclose(np.linalg.det(matrix), 1, rtol=0, atol=threshold)):
        raise ValueError("Direction cosine matrices must be proper rotations")
    return Rotation.from_matrix(matrix.swapaxes(-1, -2))


def angle2dcm(rotationAng1, rotationAng2, rotationAng3, rotationSequence="ZYX"):
    """Convert intrinsic angles in radians to passive direction cosine matrices.

    Example: angle2dcm(1.5707963267948966, 0, 0)
    """
    return _layout(_angles(rotationAng1, rotationAng2, rotationAng3, rotationSequence)
                   .as_matrix().swapaxes(-1, -2))


def angle2quat(rotationAng1, rotationAng2, rotationAng3, rotationSequence="ZYX"):
    """Convert intrinsic angles in radians to scalar-first aerospace quaternions.

    Example: angle2quat(.7854, .1, 0)
    """
    return _angles(rotationAng1, rotationAng2, rotationAng3, rotationSequence).as_quat(scalar_first=True)


def angle2rod(rotationAng1, rotationAng2, rotationAng3, rotationSequence="ZYX"):
    """Convert intrinsic angles in radians to Euler-Rodrigues vectors.

    Example: angle2rod(.7854, .1, 0)
    """
    return quat2rod(angle2quat(rotationAng1, rotationAng2, rotationAng3, rotationSequence))


def dcm2angle(dcm, rotationSequence="ZYX", *, nargout=1, tolerance=1e-6):
    """Recover up to three principal intrinsic angle columns from passive matrices.

    Example: dcm2angle(angle2dcm(.4, .2, .1), nargout=3)
    """
    return _euler_outputs(_from_dcm(dcm, tolerance), rotationSequence, nargout)


def dcm2quat(dcm, *, tolerance=1e-6):
    """Convert a passive direction cosine matrix or stack to scalar-first rows.

    Example: dcm2quat(angle2dcm(.4, .2, .1))
    """
    result = _from_dcm(dcm, tolerance).as_quat(scalar_first=True, canonical=True)
    return np.atleast_2d(result)


def dcm2rod(dcm, *, tolerance=1e-6):
    """Convert passive direction cosine matrices to Euler-Rodrigues vectors.

    Example: dcm2rod(angle2dcm(.4, .2, .1))
    """
    return quat2rod(dcm2quat(dcm, tolerance=tolerance))


def quat2angle(q, rotationSequence="ZYX", *, nargout=1):
    """Return up to three principal intrinsic angle columns from quaternion rows.

    Example: quat2angle(angle2quat(.5, .1, .2), nargout=3)
    """
    return _euler_outputs(_quaternion_rotation(q), rotationSequence, nargout)


def quat2dcm(q):
    """Return passive direction cosine matrices from scalar-first quaternion rows.

    Example: quat2dcm([1, 0, 0, 1])
    """
    return _layout(_quaternion_rotation(q).as_matrix().swapaxes(-1, -2))


def quat2rod(quat):
    """Return Euler-Rodrigues vectors from nonzero quaternion rows.

    Quaternions with zero scalar part represent a singular half turn.

    Example: quat2rod([-1, 0, 1, 0])
    """
    q = _rows(quat, (4,), "quaternions")
    if np.any(q[:, 0] == 0):
        raise ValueError("The Euler-Rodrigues vector is undefined at a half turn")
    return q[:, 1:] / q[:, :1]


def quatconj(q):
    """Conjugate scalar-first quaternion rows.

    Example: quatconj([1, 2, 3, 4])
    """
    return _rows(q, (4,), "quaternions") * [1, -1, -1, -1]


def quatdivide(q, r):
    """Right-divide quaternion rows by multiplying by the inverse of r.

    Example: quatdivide([1, 0, 0, 0], [0, 1, 0, 0])
    """
    return quatmultiply(q, quatinv(r))


def quatexp(q):
    """Return the exponential of scalar-first quaternion rows.

    Example: quatexp([0, 0, .7853981633974483, 0])
    """
    values = _rows(q, (4,), "quaternions")
    vector = values[:, 1:]
    length = np.hypot.reduce(vector, axis=1, keepdims=True)
    return np.exp(values[:, :1]) * np.hstack((np.cos(length), np.sinc(length / np.pi) * vector))


def quatinv(q):
    """Return multiplicative inverses of nonzero scalar-first quaternions.

    Example: quatinv([1, 2, 3, 4])
    """
    values = quatconj(q)
    scale = np.max(abs(values), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("Quaternion inverses require nonzero input")
    scaled = values / scale
    return (scaled / np.sum(scaled**2, axis=1, keepdims=True)) / scale


def quatlog(q):
    """Return the principal logarithm of normalized real quaternion rows.

    The negative real axis uses the positive x direction at its branch point.

    Example: quatlog(quatnormalize([1, 0, 1, 0]))
    """
    values = quatnormalize(q)
    vector = values[:, 1:]
    length = np.hypot.reduce(vector, axis=1, keepdims=True)
    angle = np.arctan2(length, values[:, :1])
    axis = np.broadcast_to([1., 0., 0.], vector.shape).copy()
    np.divide(vector, length, out=axis, where=length != 0)
    return np.hstack((np.zeros_like(angle), angle * axis))


def quatmod(q):
    """Return the Euclidean modulus of each scalar-first quaternion row.

    Example: quatmod([1, 2, 3, 4])
    """
    return np.hypot.reduce(_rows(q, (4,), "quaternions"), axis=1, keepdims=True)


def quatmultiply(q, r):
    """Compute the Hamilton product, allowing one quaternion to expand across rows.

    Example: quatmultiply([0, 1, 0, 0], [0, 0, 1, 0])
    """
    first, second = np.broadcast_arrays(_rows(q, (4,), "quaternions"), _rows(r, (4,), "quaternions"))
    a, u = first[:, :1], first[:, 1:]
    b, v = second[:, :1], second[:, 1:]
    return np.hstack((a * b - np.sum(u*v, axis=1, keepdims=True), a*v + b*u + np.cross(u, v)))


def quatnorm(q):
    """Return the sum of squared quaternion components as a column.

    Example: quatnorm([.5, -.5, .5, 0])
    """
    return np.sum(_rows(q, (4,), "quaternions")**2, axis=1, keepdims=True)


def quatnormalize(q):
    """Scale each nonzero scalar-first quaternion to unit modulus.

    Example: quatnormalize([1, 2, 3, 4])
    """
    return _unit(_rows(q, (4,), "quaternions"), "Quaternions")


def quatpower(q, pow):
    """Raise normalized quaternion rows to real scalar or per-row powers.

    Example: quatpower(quatnormalize([1, 0, 1, 0]), 2)
    """
    power, = _columns(pow)
    return quatexp(quatlog(q) * power[:, None])


def quatrotate(q, r):
    """Apply passive aerospace quaternion rotations to 3-D vector rows.

    Example: quatrotate([1, 0, 0, 1], [1, 0, 0])
    """
    return _quaternion_rotation(q).apply(_rows(r, (3,), "vectors"), inverse=True)


def rod2angle(rod, rotationSequence="ZYX", *, nargout=1):
    """Recover up to three principal intrinsic angles from Euler-Rodrigues rows.

    Example: rod2angle([0, 0, 1], nargout=3)
    """
    return quat2angle(rod2quat(rod), rotationSequence, nargout=nargout)


def rod2dcm(rod):
    """Convert Euler-Rodrigues rows to passive direction cosine matrices.

    Example: rod2dcm([0, 0, 1])
    """
    return quat2dcm(rod2quat(rod))


def rod2quat(rod):
    """Convert Euler-Rodrigues rows to unit scalar-first quaternions.

    Example: rod2quat([0, 0, 1])
    """
    values = _rows(rod, (3,), "Euler-Rodrigues vectors")
    return quatnormalize(np.column_stack((np.ones(len(values)), values)))


def dcmecef2ned(lat, lon):
    """Return passive ECEF-to-North-East-Down frame matrices from degrees.

    Example: dcmecef2ned(45, -122)
    """
    phi, lam = np.deg2rad(_columns(lat, lon))
    sp, cp, sl, cl = np.sin(phi), np.cos(phi), np.sin(lam), np.cos(lam)
    north = np.column_stack((-sp * cl, -sp * sl, cp))
    east = np.column_stack((-sl, cl, np.zeros_like(sl)))
    down = np.column_stack((-cp * cl, -cp * sl, -sp))
    return _layout(np.stack((north, east, down), axis=1))
