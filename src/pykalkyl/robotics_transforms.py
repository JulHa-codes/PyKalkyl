"""Numeric rotations and rigid transforms in the column-vector convention."""

from warnings import catch_warnings, filterwarnings

import numpy as np


def _real(values, label):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must contain finite real numbers")
    return values.astype(float, copy=False)


def _rows(values, widths, label):
    rows = np.atleast_2d(_real(values, label))
    if rows.ndim != 2 or rows.shape[1] not in widths or not rows.shape[0]:
        raise ValueError(f"Supply {label} as rows of length {' or '.join(map(str, widths))}")
    return rows


def _stack(values, sizes, label):
    a = _real(values, label)
    if a.ndim not in (2, 3) or a.shape[0] not in sizes or a.shape[0] != a.shape[1]:
        raise ValueError(f"{label} must be a square matrix or stack on the third axis")
    return np.moveaxis(a, 2, 0) if a.ndim == 3 else a


def _layout(matrices):
    if matrices.ndim == 2:
        return matrices
    if matrices.shape[0] == 1:
        return matrices[0]
    return np.moveaxis(matrices, 0, 2)


def _orthogonal(r):
    if (not np.allclose(r @ r.swapaxes(-2, -1), np.eye(r.shape[-1]), rtol=0, atol=1e-6)
            or not np.allclose(np.linalg.det(r), 1, rtol=0, atol=1e-6)):
        raise ValueError("Rotation matrices must be orthonormal with determinant +1")
    return r


def _unit(rows, label):
    scale = np.max(np.abs(rows), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError(f"{label} must be nonzero")
    scaled = rows / scale
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _axis_rotation(axang):
    from scipy.spatial.transform import Rotation

    x = _rows(axang, (4,), "axis-angle rotations")
    axes = _unit(x[:, :3], "Rotation axes")
    return Rotation.from_rotvec(axes * x[:, 3:])


def _quaternion_rotation(quat):
    from scipy.spatial.transform import Rotation

    q = _unit(_rows(quat, (4,), "quaternions"), "Quaternions")
    return Rotation.from_quat(q, scalar_first=True)


def _matrix_rotation(rotm):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(_orthogonal(_stack(rotm, (3,), "Rotation matrix")))


def _sequence(sequence):
    if (not isinstance(sequence, str) or len(sequence) != 3
            or set(sequence) - set("XYZ") or sequence[1] in (sequence[0], sequence[2])):
        raise ValueError("Supply an intrinsic Euler sequence such as 'ZYX' or 'ZYZ'")
    return sequence


def _euler_rotation(eul, sequence):
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler(_sequence(sequence), _rows(eul, (3,), "Euler angles"))


def _euler_angles(rot, sequence, return_alternate):
    seq = _sequence(sequence)
    with catch_warnings():
        # At a singular angle the third intrinsic angle can be set to zero.
        filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        angles = np.atleast_2d(rot.as_euler(seq))
    if not return_alternate:
        return angles
    other = angles + [np.pi, 0, np.pi]
    other[:, 1] = -angles[:, 1] if seq[0] == seq[2] else np.pi - angles[:, 1]
    return angles, (other + np.pi) % (2 * np.pi) - np.pi


def _axis_angles(rot):
    vectors = np.atleast_2d(rot.as_rotvec())
    angles = np.linalg.norm(vectors, axis=1, keepdims=True)
    axes = np.tile([1., 0., 0.], (angles.size, 1))
    np.divide(vectors, angles, out=axes, where=angles != 0)
    return np.hstack((axes, angles))


def axang2quat(axang):
    """Convert axis-angle rows [x, y, z, radians] to scalar-first quaternions.

    Example: q = axang2quat([1, 0, 0, 1.5707963267948966])
    """
    return _axis_rotation(axang).as_quat(scalar_first=True)


def axang2rotm(axang):
    """Convert axis-angle rows to a premultiplying matrix or third-axis stack.

    Example: R = axang2rotm([0, 0, 1, 1.5707963267948966])
    """
    return _layout(_axis_rotation(axang).as_matrix())


def eul2quat(eul, sequence="ZYX"):
    """Convert rows of intrinsic Euler angles in radians to [w, x, y, z] rows.

    Example: q = eul2quat([0.4, 0.1, -0.3])
    """
    return _euler_rotation(eul, sequence).as_quat(scalar_first=True)


def eul2rotm(eul, sequence="ZYX"):
    """Convert intrinsic Euler angle rows to premultiplying rotation matrices.

    Example: R = eul2rotm([0, 1.5707963267948966, 1.5707963267948966], 'ZYZ')
    """
    return _layout(_euler_rotation(eul, sequence).as_matrix())


def quat2axang(quat):
    """Convert numeric scalar-first quaternions to principal axis-angle rows.

    Example: axang = quat2axang([0.7071, 0.7071, 0, 0])
    """
    return _axis_angles(_quaternion_rotation(quat))


def quat2eul(quat, sequence="ZYX", *, return_alternate=False):
    """Convert scalar-first quaternion rows to intrinsic Euler angles in radians.

    Example: angles = quat2eul([0.7071, 0.7071, 0, 0])
    """
    return _euler_angles(_quaternion_rotation(quat), sequence, return_alternate)


def quat2rotm(quat):
    """Convert scalar-first numeric quaternions to rotation matrices.

    Example: R = quat2rotm([0.7071, 0, 0, 0.7071])
    """
    return _layout(_quaternion_rotation(quat).as_matrix())


def rotm2axang(rotm):
    """Convert a 3-D rotation matrix or stack to principal axis-angle rows.

    Example: axang = rotm2axang([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    """
    return _axis_angles(_matrix_rotation(rotm))


def rotm2eul(rotm, sequence="ZYX", *, return_alternate=False):
    """Convert premultiplying matrices to intrinsic Euler angle rows in radians.

    Example: angles = rotm2eul([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    """
    return _euler_angles(_matrix_rotation(rotm), sequence, return_alternate)


def rotm2quat(rotm):
    """Convert 3-D rotation matrices to scalar-first unit quaternion rows.

    Example: q = rotm2quat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    """
    return np.atleast_2d(_matrix_rotation(rotm).as_quat(canonical=True, scalar_first=True))


def _homogeneous(tform):
    matrices = _stack(tform, (3, 4), "Homogeneous transformation")
    width = matrices.shape[-1]
    if not np.allclose(matrices[..., -1, :], np.eye(width)[-1], rtol=0, atol=1e-10):
        raise ValueError("Supply a homogeneous transform with bottom row [0, ..., 0, 1]")
    _orthogonal(matrices[..., :-1, :-1])
    return matrices


def rotm2tform(rotm):
    """Embed 2-D or 3-D rotation matrices in homogeneous transforms.

    Example: T = rotm2tform([[0, -1], [1, 0]])
    """
    matrices = _orthogonal(_stack(rotm, (2, 3), "Rotation matrix"))
    width = matrices.shape[-1] + 1
    result = np.zeros(matrices.shape[:-2] + (width, width))
    result[..., :-1, :-1] = matrices
    result[..., -1, -1] = 1
    return _layout(result)


def tform2rotm(tform):
    """Extract the rotation block from 2-D or 3-D homogeneous transforms.

    Example: R = tform2rotm([[1, 0, 2], [0, 1, 3], [0, 0, 1]])
    """
    return _layout(_homogeneous(tform)[..., :-1, :-1].copy())


def trvec2tform(trvec):
    """Build 2-D or 3-D homogeneous transforms from Cartesian translation rows.

    Example: T = trvec2tform([1, 2, 3])
    """
    vectors = _rows(trvec, (2, 3), "translations")
    width = vectors.shape[1] + 1
    result = np.broadcast_to(np.eye(width), (len(vectors), width, width)).copy()
    result[:, :-1, -1] = vectors
    return _layout(result)


def tform2trvec(tform):
    """Extract Cartesian translation rows from homogeneous transforms.

    Example: v = tform2trvec([[1, 0, 2], [0, 1, 3], [0, 0, 1]])
    """
    return np.atleast_2d(_homogeneous(tform)[..., :-1, -1]).copy()
