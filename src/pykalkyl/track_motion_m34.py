"""M34 tracking commands: quaternion helpers and the turn-rate and Singer motion models."""

import math

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from .comms_aero_m28 import quatinterp
from .comms_util_m28 import positive, real, scalar
from .statistical_learning import _outputs


def _sq(a):
    a = np.asarray(a)
    return a.item() if a.size == 1 else a


# ---------------------------------------------------------------- quaternion helpers (scalar-first [w x y z])

def _quats(q, name="q"):
    a = np.atleast_2d(real(q, name))
    if a.ndim != 2 or a.shape[1] != 4 or a.shape[0] == 0:
        raise ValueError(f"{name} must be a quaternion [w x y z] or an N-by-4 array of quaternions")
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError(f"{name} must be nonzero")
    return a / norm


def _rot(q, name="q"):
    return Rotation.from_quat(_quats(q, name), scalar_first=True)


def _points(p):
    a = np.atleast_2d(real(p, "p"))
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("p must be a 3-vector or an N-by-3 array of points")
    return a


def _apply(q, p, inverse):
    rot = _rot(q)
    pts = _points(p)
    if len(rot) not in (1, len(pts)) and len(pts) != 1:
        raise ValueError("q and p must have equal row counts or one of them a single row")
    if len(rot) == 1:
        out = rot.apply(pts, inverse=inverse)
    elif len(pts) == 1:
        out = rot.apply(np.repeat(pts, len(rot), axis=0), inverse=inverse)
    else:
        out = rot.apply(pts, inverse=inverse)
    return out[0] if out.shape[0] == 1 else out


def rotatepoint(q, p):
    """Rotate points p (3-vector or N-by-3) actively by unit quaternions q ([w x y z] rows).

    Example: rotatepoint([0.7071067811865476, 0, 0, 0.7071067811865476], [1, 0, 0])
    """
    return _apply(q, p, False)


def rotateframe(q, p):
    """Express points p in a coordinate frame rotated by the quaternions q (the inverse of rotatepoint).

    Example: rotateframe([0.7071067811865476, 0, 0, 0.7071067811865476], [1, 0, 0])
    """
    return _apply(q, p, True)


def rotmat(q, type="point"):
    """Rotation matrix of quaternion rows q; 'point' rotates points, 'frame' is its transpose. N quaternions stack on the third axis.

    Example: rotmat([0.7071067811865476, 0, 0, 0.7071067811865476], 'point')
    """
    kind = str(type).lower()
    if kind not in ("point", "frame"):
        raise ValueError("type must be 'point' or 'frame'")
    m = np.atleast_3d(_rot(q).as_matrix()) if _rot(q).as_matrix().ndim == 2 else _rot(q).as_matrix()
    if kind == "frame":
        m = m.swapaxes(-2, -1)
    return m[0] if m.shape[0] == 1 else np.moveaxis(m, 0, 2)


def rotvec(q):
    """Rotation vector (axis times angle, radians) of each quaternion row.

    Example: rotvec([0.7071067811865476, 0, 0, 0.7071067811865476])
    """
    out = np.atleast_2d(_rot(q).as_rotvec())
    return out[0] if out.shape[0] == 1 else out


def rotvecd(q):
    """Rotation vector of each quaternion row with the angle in degrees.

    Example: rotvecd([0.7071067811865476, 0, 0, 0.7071067811865476])
    """
    return np.degrees(rotvec(q))


def eulerd(q, rotationorder="ZYX", pointorframe="frame"):
    """Intrinsic Euler angles in degrees of quaternion rows; 'point' uses the quaternion, 'frame' its conjugate.

    rotationorder is a three-letter sequence of distinct axes such as 'ZYX' or 'ZYZ'.

    Example: eulerd([0.9238795325112867, 0, 0, 0.3826834323650898], 'ZYX', 'point')
    """
    kind = str(pointorframe).lower()
    if kind not in ("point", "frame"):
        raise ValueError("pointorframe must be 'point' or 'frame'")
    seq = str(rotationorder).upper()
    if len(seq) != 3 or set(seq) - set("XYZ") or seq[0] == seq[1] or seq[1] == seq[2]:
        raise ValueError("rotationorder must be three axis letters with no repeated neighbours, such as 'ZYX'")
    rot = _rot(q)
    if kind == "frame":
        rot = rot.inv()
    out = np.degrees(np.atleast_2d(rot.as_euler(seq)))
    return out[0] if out.shape[0] == 1 else out


def meanrot(q):
    """Average rotation of quaternion rows: the dominant eigenvector of the sum of outer products (sign chosen with w >= 0).

    Example: meanrot([[1, 0, 0, 0], [0.9961946980917455, 0.08715574274765817, 0, 0]])
    """
    a = _quats(q)
    vals, vecs = np.linalg.eigh(a.T @ a)
    m = vecs[:, -1]
    return -m if m[0] < 0 else m


def slerp(q1, q2, t):
    """Spherical interpolation between quaternions q1 and q2 (rows [w x y z]) at fractions t along the shorter arc.

    Example: slerp([1, 0, 0, 0], [0, 0, 0, 1], 0.5)
    """
    out = quatinterp(q1, q2, t, "slerp")
    return out[0] if out.shape[0] == 1 else out


# ---------------------------------------------------------------- state helpers

def _states(state, sizes, name="state"):
    a = real(state, name)
    one = a.ndim <= 1
    a = a.reshape(-1, 1) if one else a
    if a.ndim != 2 or a.shape[0] not in sizes:
        raise ValueError(f"{name} must have {' or '.join(map(str, sizes))} rows")
    return a, one


def _noise_args(a, b):
    if b is None:
        return None, 1.0 if a is None else scalar(a, "dt")
    return a, scalar(b, "dt")


def _sinc_half(phi):
    return np.sinc(phi / (2 * np.pi))


def _dsinc_half(phi):
    safe = np.where(np.abs(phi) < 1e-6, 1.0, phi)
    return np.where(np.abs(phi) < 1e-6, -phi / 12.0, (np.cos(safe / 2) - _sinc_half(safe)) / safe)


def ctrv(state, a=None, b=None):
    """Propagate constant-turn-rate-and-velocity states [x; y; s; theta; omega] (optionally [...; z; vz]) by dt.

    Angles are degrees and degrees per second. Call ctrv(state), ctrv(state, dt) or ctrv(state, w, dt) where w holds the
    process noise accelerations [ah; ayaw] (plus az in three dimensions). Columns are separate states.

    Example: ctrv([1, 2, 2, 30, 1], 1)
    """
    s, one = _states(state, (5, 7))
    w, dt = _noise_args(a, b)
    x, y, sp, th, om = s[:5]
    phi = np.radians(om) * dt
    u = np.radians(th) + phi / 2
    g = _sinc_half(phi)
    out = s.copy()
    out[0] = x + sp * dt * np.cos(u) * g
    out[1] = y + sp * dt * np.sin(u) * g
    out[3] = th + om * dt
    if s.shape[0] == 7:
        out[5] = s[5] + s[6] * dt
    if w is not None:
        wv = real(w, "w")
        wv = wv.reshape(-1, 1) if wv.ndim <= 1 else wv
        need = 2 if s.shape[0] == 5 else 3
        if wv.shape[0] != need or wv.shape[1] not in (1, s.shape[1]):
            raise ValueError(f"w must have {need} rows and one column or one column per state")
        ah, ayaw = wv[0], wv[1]
        out[0] = out[0] + 0.5 * ah * dt ** 2 * np.cos(np.radians(th))
        out[1] = out[1] + 0.5 * ah * dt ** 2 * np.sin(np.radians(th))
        out[2] = sp + ah * dt
        out[3] = out[3] + 0.5 * ayaw * dt ** 2
        out[4] = om + ayaw * dt
        if need == 3:
            out[5] = out[5] + 0.5 * wv[2] * dt ** 2
            out[6] = s[6] + wv[2] * dt
    return out[:, 0] if one else out


def ctrvjac(state, dt=1):
    """Jacobian of ctrv with respect to the state (square matrix; stacked on the third axis for several states).

    Example: ctrvjac([1, 2, 2, 30, 1], 1)
    """
    s, one = _states(state, (5, 7))
    dt = scalar(dt, "dt")
    d = s.shape[0]
    mats = []
    for col in range(s.shape[1]):
        sp, th, om = s[2, col], np.radians(s[3, col]), np.radians(s[4, col])
        phi = om * dt
        u = th + phi / 2
        g, dg = _sinc_half(phi), _dsinc_half(phi)
        j = np.eye(d)
        deg = np.pi / 180
        j[0, 2] = dt * np.cos(u) * g
        j[1, 2] = dt * np.sin(u) * g
        j[0, 3] = -sp * dt * np.sin(u) * g * deg
        j[1, 3] = sp * dt * np.cos(u) * g * deg
        j[0, 4] = sp * dt * (-np.sin(u) * dt / 2 * g + np.cos(u) * dg * dt) * deg
        j[1, 4] = sp * dt * (np.cos(u) * dt / 2 * g + np.sin(u) * dg * dt) * deg
        j[3, 4] = dt
        if d == 7:
            j[5, 6] = dt
        mats.append(j)
    out = np.array(mats)
    return out[0] if one else np.moveaxis(out, 0, 2)


def _meas_frame(frame):
    f = str(frame).lower()
    if f not in ("rectangular", "spherical"):
        raise ValueError("frame must be 'rectangular' or 'spherical'")
    return f


def _vec3(value, name, default):
    if value is None:
        return default
    v = real(value, name).reshape(-1)
    if v.size != 3:
        raise ValueError(f"{name} must have three entries")
    return v


def _measure(pos, vel, frame, spos, svel):
    f = _meas_frame(frame)
    if f == "rectangular":
        return pos
    rel = pos - spos[:, None]
    rv = vel - svel[:, None]
    rho = np.hypot(rel[0], rel[1])
    r = np.linalg.norm(rel, axis=0)
    if np.any(r == 0):
        raise ValueError("The state coincides with the sensor position")
    return np.vstack((np.degrees(np.arctan2(rel[1], rel[0])), np.degrees(np.arctan2(rel[2], rho)), r,
                      np.sum(rel * rv, axis=0) / r))


def _meas_jacobian(pos, vel, dpos, dvel, frame, spos, svel):
    """Chain rule from Cartesian measurement partials to the state (dpos, dvel are 3-by-d)."""
    if _meas_frame(frame) == "rectangular":
        return dpos
    rel = pos - spos
    rv = vel - svel
    r = np.linalg.norm(rel)
    if r == 0:
        raise ValueError("The state coincides with the sensor position")
    rho2 = rel[0] ** 2 + rel[1] ** 2
    rho = math.sqrt(rho2)
    deg = 180 / math.pi
    daz = np.array([-rel[1] / rho2, rel[0] / rho2, 0.0]) * deg if rho2 > 0 else np.zeros(3)
    del_ = np.array([-rel[2] * rel[0] / (rho * r ** 2), -rel[2] * rel[1] / (rho * r ** 2), rho / r ** 2]) * deg \
        if rho2 > 0 else np.zeros(3)
    dr = rel / r
    rr = rel @ rv / r
    drr_pos = rv / r - rr * rel / r ** 2
    drr_vel = rel / r
    return np.vstack((daz @ dpos, del_ @ dpos, dr @ dpos, drr_pos @ dpos + drr_vel @ dvel))


def _ctrv_cartesian(s):
    th = np.radians(s[3])
    z = s[5] if s.shape[0] == 7 else np.zeros_like(s[0])
    vz = s[6] if s.shape[0] == 7 else np.zeros_like(s[0])
    return np.vstack((s[0], s[1], z)), np.vstack((s[2] * np.cos(th), s[2] * np.sin(th), vz))


def ctrvmeas(state, frame="rectangular", sensorpos=None, sensorvel=None):
    """Measurement of ctrv states: [x; y; z] (rectangular) or [az; el; r; rr] in degrees, metres, m/s (spherical).

    sensorpos and sensorvel (3 entries each) describe the sensor in the same axes; range rate is positive when receding.

    Example: ctrvmeas([1, 10, 2, 20, 5, 1.5, 0], 'spherical')
    """
    s, one = _states(state, (5, 7))
    pos, vel = _ctrv_cartesian(s)
    out = _measure(pos, vel, frame, _vec3(sensorpos, "sensorpos", np.zeros(3)), _vec3(sensorvel, "sensorvel", np.zeros(3)))
    return out[:, 0] if one else out


def ctrvmeasjac(state, frame="rectangular", sensorpos=None, sensorvel=None):
    """Jacobian of ctrvmeas with respect to the state (rows follow the measurement, columns the state).

    Example: ctrvmeasjac([1, 10, 2, 20, 5], 'spherical')
    """
    s, _ = _states(state, (5, 7))
    if s.shape[1] != 1:
        raise ValueError("state must be a single state vector")
    d = s.shape[0]
    pos, vel = _ctrv_cartesian(s)
    th = math.radians(s[3, 0])
    dpos = np.zeros((3, d))
    dvel = np.zeros((3, d))
    dpos[0, 0] = dpos[1, 1] = 1.0
    if d == 7:
        dpos[2, 5] = 1.0
        dvel[2, 6] = 1.0
    dvel[0, 2], dvel[1, 2] = math.cos(th), math.sin(th)
    dvel[0, 3], dvel[1, 3] = -s[2, 0] * math.sin(th) * math.pi / 180, s[2, 0] * math.cos(th) * math.pi / 180
    return _meas_jacobian(pos[:, 0], vel[:, 0], dpos, dvel, frame, _vec3(sensorpos, "sensorpos", np.zeros(3)),
                          _vec3(sensorvel, "sensorvel", np.zeros(3)))


# ---------------------------------------------------------------- Singer acceleration model

def _tau_vector(tau, dims):
    t = np.atleast_1d(positive(tau, "tau")).reshape(-1)
    if t.size == 1:
        t = np.full(dims, t[0])
    if t.size != dims:
        raise ValueError("tau must be a scalar or have one entry per spatial dimension")
    return t


def _singer_matrix(tau):
    al = 1.0 / tau
    return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -al]])


def _singer_block(dt, tau):
    return expm(_singer_matrix(tau) * dt)


def _singer_f(dims, dt, tau):
    f = np.zeros((3 * dims, 3 * dims))
    for k in range(dims):
        f[3 * k:3 * k + 3, 3 * k:3 * k + 3] = _singer_block(dt, tau[k])
    return f


def singer(state, dt=1, tau=20):
    """Propagate Singer-model states [x; vx; ax; y; vy; ay; ...] by dt; acceleration decays with time constant tau (s).

    tau is a scalar or one value per spatial axis. Columns are separate states.

    Example: singer([1, 1, 0, 2, 5, -2], 1, 20)
    """
    s, one = _states(state, (3, 6, 9))
    out = _singer_f(s.shape[0] // 3, scalar(dt, "dt"), _tau_vector(tau, s.shape[0] // 3)) @ s
    return out[:, 0] if one else out


def singerjac(state, dt=1, tau=20):
    """Jacobian of singer: the block-diagonal state transition matrix (the model is linear).

    Example: singerjac([1, 1, 0, 2, 5, -2], 1, 20)
    """
    s, _ = _states(state, (3, 6, 9))
    return _singer_f(s.shape[0] // 3, scalar(dt, "dt"), _tau_vector(tau, s.shape[0] // 3))


def singerProcessNoise(state, dt=1, tau=20, sigma=1):
    """Process-noise covariance of the Singer model (block diagonal, 3-by-3 per axis) for step dt.

    tau is the manoeuvre time constant (s) and sigma the acceleration standard deviation (m/s^2), each scalar or per axis.

    Example: singerProcessNoise([1, 1, 0, 2, 5, -2], 1, 20, 1)
    """
    s, _ = _states(state, (3, 6, 9))
    dims = s.shape[0] // 3
    t = scalar(dt, "dt")
    if t <= 0:
        raise ValueError("dt must be positive")
    taus = _tau_vector(tau, dims)
    sig = np.atleast_1d(real(sigma, "sigma")).reshape(-1)
    if sig.size == 1:
        sig = np.full(dims, sig[0])
    if sig.size != dims or np.any(sig < 0):
        raise ValueError("sigma must be nonnegative with one value or one per spatial dimension")
    q = np.zeros((3 * dims, 3 * dims))
    for k in range(dims):
        # Van Loan integral of exp(A s) B B^T exp(A^T s) over the step; the acceleration is an exponentially
        # correlated process with variance sigma^2, i.e. driven by white noise of intensity 2*sigma^2/tau.
        a_mat = _singer_matrix(taus[k])
        b_vec = np.array([[0.0], [0.0], [1.0]])
        big = np.zeros((6, 6))
        big[:3, :3] = -a_mat
        big[:3, 3:] = (2.0 / taus[k] * sig[k] ** 2) * (b_vec @ b_vec.T)
        big[3:, 3:] = a_mat.T
        e = expm(big * t)
        block = e[3:, 3:].T @ e[:3, 3:]
        q[3 * k:3 * k + 3, 3 * k:3 * k + 3] = (block + block.T) / 2
    return q


def _singer_cartesian(s):
    dims = s.shape[0] // 3
    pos = np.zeros((3, s.shape[1]))
    vel = np.zeros((3, s.shape[1]))
    for k in range(dims):
        pos[k], vel[k] = s[3 * k], s[3 * k + 1]
    return pos, vel


def singermeas(state, frame="rectangular", sensorpos=None, sensorvel=None):
    """Measurement of Singer states: [x; y; z] or spherical [az; el; r; rr] (degrees, metres, m/s); missing axes are zero.

    Example: singermeas([1, 1, 0, 2, 5, -2], 'spherical', [0, 0, 0])
    """
    s, one = _states(state, (3, 6, 9))
    pos, vel = _singer_cartesian(s)
    out = _measure(pos, vel, frame, _vec3(sensorpos, "sensorpos", np.zeros(3)), _vec3(sensorvel, "sensorvel", np.zeros(3)))
    return out[:, 0] if one else out


def singermeasjac(state, frame="rectangular", sensorpos=None, sensorvel=None):
    """Jacobian of singermeas with respect to the Singer state.

    Example: singermeasjac([1, 1, 0, 2, 5, -2], 'spherical', [0, 0, 0])
    """
    s, _ = _states(state, (3, 6, 9))
    if s.shape[1] != 1:
        raise ValueError("state must be a single state vector")
    d = s.shape[0]
    pos, vel = _singer_cartesian(s)
    dpos = np.zeros((3, d))
    dvel = np.zeros((3, d))
    for k in range(d // 3):
        dpos[k, 3 * k] = 1.0
        dvel[k, 3 * k + 1] = 1.0
    return _meas_jacobian(pos[:, 0], vel[:, 0], dpos, dvel, frame, _vec3(sensorpos, "sensorpos", np.zeros(3)),
                          _vec3(sensorvel, "sensorvel", np.zeros(3)))
