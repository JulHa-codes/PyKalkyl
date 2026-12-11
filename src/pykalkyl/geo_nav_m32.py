"""Tracking motion/measurement models, orientation-from-sensors helpers and local coordinates (M32)."""

import numpy as np

from .geo_common_m32 import real, scalar, shaped
from .mapping_geodesy import ecef2ned, enu2geodetic, geodetic2enu, wgs84Ellipsoid
from .robotics_transforms import quat2rotm, rotm2quat

_G = 9.81


def _states(state, sizes, name="state"):
    arr = real(state, name)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] not in sizes:
        raise ValueError(f"{name} must have {' or '.join(map(str, sizes))} rows (one state per column)")
    return arr


def _dt(value):
    return scalar(value, "dt")


def _noise(w, rows, columns):
    arr = real(w, "w")
    if arr.size == 1:
        return np.full((rows, columns), float(arr.reshape(-1)[0]))
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape != (rows, columns):
        raise ValueError(f"w must be a scalar or a {rows}-by-{columns} matrix")
    return arr


def _split(args):
    if len(args) == 0:
        return None, 1.0
    if len(args) == 1:
        return None, _dt(args[0])
    if len(args) == 2:
        return args[0], _dt(args[1])
    raise ValueError("Use (state), (state, dt) or (state, w, dt)")


def _shape_back(result, original):
    return result[:, 0] if np.asarray(original).ndim == 1 else result


def constvel(state, *args):
    """Advance Cartesian states [x;vx;y;vy;z;vz] (1-D, 2-D or 3-D) by a constant-velocity step.

    Optional arguments are dt (default 1 s, negative steps back) or w, dt where w is acceleration noise per axis.

    Example: constvel([1, 1, 2, 1], 1.5)
    """
    s = _states(state, (2, 4, 6))
    w, dt = _split(args)
    out = s.copy()
    dims = s.shape[0] // 2
    noise = None if w is None else _noise(w, dims, s.shape[1])
    for d in range(dims):
        out[2 * d] = s[2 * d] + s[2 * d + 1] * dt
        if noise is not None:
            out[2 * d] += noise[d] * dt * dt / 2
            out[2 * d + 1] = s[2 * d + 1] + noise[d] * dt
    return _shape_back(out, state)


def constveljac(state, *args):
    """Jacobian of constvel with respect to the state for the first state column; args as in constvel (dt only).

    Example: constveljac([1, 1, 2, 1], 0.5)
    """
    s = _states(state, (2, 4, 6))
    dt = _dt(args[-1]) if args else 1.0
    n = s.shape[0]
    jac = np.eye(n)
    for d in range(n // 2):
        jac[2 * d, 2 * d + 1] = dt
    return jac


def constacc(state, *args):
    """Advance Cartesian states [x;vx;ax;y;vy;ay;z;vz;az] by a constant-acceleration step.

    Optional arguments are dt (default 1 s) or w, dt where w is jerk noise per axis.

    Example: constacc([0, 1, 2], 2)
    """
    s = _states(state, (3, 6, 9))
    w, dt = _split(args)
    out = s.copy()
    dims = s.shape[0] // 3
    noise = None if w is None else _noise(w, dims, s.shape[1])
    for d in range(dims):
        p, v, a = s[3 * d], s[3 * d + 1], s[3 * d + 2]
        out[3 * d] = p + v * dt + a * dt * dt / 2
        out[3 * d + 1] = v + a * dt
        if noise is not None:
            out[3 * d] += noise[d] * dt ** 3 / 6
            out[3 * d + 1] += noise[d] * dt * dt / 2
            out[3 * d + 2] = a + noise[d] * dt
    return _shape_back(out, state)


def constaccjac(state, *args):
    """Jacobian of constacc with respect to the state for the first state column; args as in constacc (dt only).

    Example: constaccjac([0, 1, 2], 2)
    """
    s = _states(state, (3, 6, 9))
    dt = _dt(args[-1]) if args else 1.0
    n = s.shape[0]
    jac = np.eye(n)
    for d in range(n // 3):
        jac[3 * d, 3 * d + 1] = dt
        jac[3 * d, 3 * d + 2] = dt * dt / 2
        jac[3 * d + 1, 3 * d + 2] = dt
    return jac


def _turn_terms(omega_deg, dt):
    """Return wt, sin(wt)/w and (1-cos(wt))/w in forms that stay accurate as the turn rate tends to zero."""
    w = np.deg2rad(omega_deg)
    wt = w * dt
    sin_over = dt * np.sinc(wt / np.pi)
    cos_over = w * dt * dt / 2 * np.sinc(wt / (2 * np.pi)) ** 2
    return wt, sin_over, cos_over


def _turn_derivatives(w, dt):
    """d/dw of sin(wt)/w and (1-cos(wt))/w for a scalar turn rate in rad/s."""
    wt = w * dt
    if abs(wt) < 1e-2:
        return (-w * dt ** 3 / 3 + w ** 3 * dt ** 5 / 30,
                dt * dt / 2 - w * w * dt ** 4 / 8 + w ** 4 * dt ** 6 / 144)
    c, sn = np.cos(wt), np.sin(wt)
    return (dt * c * w - sn) / w ** 2, (dt * sn * w - (1 - c)) / w ** 2


def constturn(state, *args):
    """Advance coordinated-turn states [x;vx;y;vy;omega] or [x;vx;y;vy;omega;z;vz]; omega in degrees per second.

    Optional arguments are dt (default 1 s) or w, dt with noise rows [ax;ay;alpha] (plus az for 3-D states).

    Example: constturn([500, 0, 0, 100, 12])
    """
    s = _states(state, (5, 7))
    w, dt = _split(args)
    x, vx, y, vy, om = s[0], s[1], s[2], s[3], s[4]
    wt, sin_over, cos_over = _turn_terms(om, dt)
    out = s.copy()
    out[0] = x + vx * sin_over - vy * cos_over
    out[1] = vx * np.cos(wt) - vy * np.sin(wt)
    out[2] = y + vx * cos_over + vy * sin_over
    out[3] = vx * np.sin(wt) + vy * np.cos(wt)
    if s.shape[0] == 7:
        out[5] = s[5] + s[6] * dt
    if w is not None:
        rows = 3 if s.shape[0] == 5 else 4
        n = _noise(w, rows, s.shape[1])
        out[0] += n[0] * dt * dt / 2
        out[1] += n[0] * dt
        out[2] += n[1] * dt * dt / 2
        out[3] += n[1] * dt
        out[4] += n[2] * dt
        if rows == 4:
            out[5] += n[3] * dt * dt / 2
            out[6] += n[3] * dt
    return _shape_back(out, state)


def constturnjac(state, *args):
    """Jacobian of constturn with respect to the state (omega in degrees per second) for the first state column.

    Example: constturnjac([500, 0, 0, 100, 12], 1)
    """
    s = _states(state, (5, 7))
    dt = _dt(args[-1]) if args else 1.0
    x, vx, y, vy, om = (float(s[i, 0]) for i in range(5))
    wt, sin_over, cos_over = (float(v) for v in _turn_terms(np.array(om), dt))
    dsin, dcos = _turn_derivatives(float(np.deg2rad(om)), dt)
    c, sn = np.cos(wt), np.sin(wt)
    n = s.shape[0]
    jac = np.eye(n)
    jac[0, 1], jac[0, 3], jac[0, 4] = sin_over, -cos_over, (vx * dsin - vy * dcos) * np.pi / 180
    jac[1, 1], jac[1, 3], jac[1, 4] = c, -sn, (-vx * sn - vy * c) * dt * np.pi / 180
    jac[2, 1], jac[2, 3], jac[2, 4] = cos_over, sin_over, (vx * dcos + vy * dsin) * np.pi / 180
    jac[3, 1], jac[3, 3], jac[3, 4] = sn, c, (vx * c - vy * sn) * dt * np.pi / 180
    if n == 7:
        jac[5, 6] = dt
    return jac


# ---- measurement models ------------------------------------------------------------------
def _selectors(kind, n):
    """3-by-n selection matrices that extract Cartesian position and velocity from a state vector."""
    pos, vel = np.zeros((3, n)), np.zeros((3, n))
    if kind == "cv":
        for d in range(n // 2):
            pos[d, 2 * d], vel[d, 2 * d + 1] = 1, 1
    elif kind == "ca":
        for d in range(n // 3):
            pos[d, 3 * d], vel[d, 3 * d + 1] = 1, 1
    else:
        pos[0, 0], vel[0, 1], pos[1, 2], vel[1, 3] = 1, 1, 1, 1
        if n == 7:
            pos[2, 5], vel[2, 6] = 1, 1
    return pos, vel


def _frame_inputs(frame, sensorpos, sensorvel, laxes):
    kind = str(frame).lower()
    if kind not in ("rectangular", "spherical"):
        raise ValueError("frame must be 'rectangular' or 'spherical'")
    sp = np.zeros(3) if sensorpos is None else real(sensorpos, "sensorpos").ravel()
    sv = np.zeros(3) if sensorvel is None else real(sensorvel, "sensorvel").ravel()
    axes = np.eye(3) if laxes is None else real(laxes, "laxes")
    if sp.size != 3 or sv.size != 3 or axes.shape != (3, 3):
        raise ValueError("sensorpos and sensorvel need 3 elements and laxes must be 3-by-3")
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-8):
        raise ValueError("laxes must be orthogonal")
    return kind, sp, sv, axes


def _measure(kind_model, state, sizes, frame, sensorpos, sensorvel, laxes):
    s = _states(state, sizes)
    kind, sp, sv, axes = _frame_inputs(frame, sensorpos, sensorvel, laxes)
    sel_p, sel_v = _selectors(kind_model, s.shape[0])
    rel_p = axes.T @ (sel_p @ s - sp[:, None])
    rel_v = axes.T @ (sel_v @ s - sv[:, None])
    if kind == "rectangular":
        return _shape_back(rel_p, state)
    x, y, z = rel_p
    rng = np.linalg.norm(rel_p, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(rng > 0, np.sum(rel_p * rel_v, axis=0) / rng, 0.0)
    out = np.vstack((np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y))), rng, rate))
    return _shape_back(out, state)


def _measure_jacobian(kind_model, state, sizes, frame, sensorpos, sensorvel, laxes):
    s = _states(state, sizes)[:, :1]
    kind, sp, sv, axes = _frame_inputs(frame, sensorpos, sensorvel, laxes)
    sel_p, sel_v = _selectors(kind_model, s.shape[0])
    dp, dv = axes.T @ sel_p, axes.T @ sel_v
    if kind == "rectangular":
        return dp
    p = (axes.T @ (sel_p @ s[:, 0] - sp))
    v = (axes.T @ (sel_v @ s[:, 0] - sv))
    x, y, z = p
    rho2 = x * x + y * y
    r = np.linalg.norm(p)
    if rho2 == 0 or r == 0:
        raise ValueError("The spherical Jacobian is undefined at the sensor position or on the vertical axis")
    k = 180 / np.pi
    d_az = k * (x * dp[1] - y * dp[0]) / rho2
    rho = np.sqrt(rho2)
    d_rho = (x * dp[0] + y * dp[1]) / rho
    d_el = k * (rho * dp[2] - z * d_rho) / (rho2 + z * z)
    d_r = p @ dp / r
    d_rr = (v @ dp + p @ dv) / r - (p @ v) * (p @ dp) / r ** 3
    return np.vstack((d_az, d_el, d_r, d_rr))


def cvmeas(state, frame="rectangular", sensorpos=None, sensorvel=None, laxes=None):
    """Measurement of constant-velocity states: [x;y;z] or, for 'spherical', [az;el;r;rangerate] (degrees, m, m/s).

    Position and velocity are taken relative to the sensor and expressed in the sensor axes (laxes maps sensor to global).

    Example: cvmeas([100, 5, 50, -2], "spherical")
    """
    return _measure("cv", state, (2, 4, 6), frame, sensorpos, sensorvel, laxes)


def cvmeasjac(state, frame="rectangular", sensorpos=None, sensorvel=None, laxes=None):
    """Jacobian of cvmeas with respect to the state for the first state column.

    Example: cvmeasjac([100, 5, 50, -2], "spherical")
    """
    return _measure_jacobian("cv", state, (2, 4, 6), frame, sensorpos, sensorvel, laxes)


def cameas(state, frame="rectangular", sensorpos=None, sensorvel=None, laxes=None):
    """Measurement of constant-acceleration states [x;vx;ax;y;vy;ay;z;vz;az]; frames as in cvmeas.

    Example: cameas([100, 5, 0.1, 50, -2, 0.2], "spherical")
    """
    return _measure("ca", state, (3, 6, 9), frame, sensorpos, sensorvel, laxes)


def cameasjac(state, frame="rectangular", sensorpos=None, sensorvel=None, laxes=None):
    """Jacobian of cameas with respect to the state for the first state column.

    Example: cameasjac([100, 5, 0.1, 50, -2, 0.2], "spherical")
    """
    return _measure_jacobian("ca", state, (3, 6, 9), frame, sensorpos, sensorvel, laxes)


def ctmeas(state, frame="rectangular", sensorpos=None, sensorvel=None, laxes=None):
    """Measurement of coordinated-turn states [x;vx;y;vy;omega(;z;vz)]; frames as in cvmeas.

    Example: ctmeas([100, 5, 50, -2, 3], "spherical")
    """
    return _measure("ct", state, (5, 7), frame, sensorpos, sensorvel, laxes)


def ctmeasjac(state, frame="rectangular", sensorpos=None, sensorvel=None, laxes=None):
    """Jacobian of ctmeas with respect to the state for the first state column (zero column for omega).

    Example: ctmeasjac([100, 5, 50, -2, 3], "spherical")
    """
    return _measure_jacobian("ct", state, (5, 7), frame, sensorpos, sensorvel, laxes)


# ---- local coordinates ----------------------------------------------------------------------
def _origin(origin):
    o = real(origin, "origin").ravel()
    if o.size != 3 or abs(o[0]) > 90:
        raise ValueError("origin must be [lat lon alt] with latitude within +-90")
    return o


def latlon2local(lat, lon, alt, origin):
    """East, north and up metres of WGS84 positions relative to an origin [lat lon alt] (degrees, metres).

    Example: east, north, up = latlon2local(48.001, 11.002, 510, [48, 11, 500])
    """
    o = _origin(origin)
    return geodetic2enu(lat, lon, alt, o[0], o[1], o[2], wgs84Ellipsoid())


def local2latlon(xEast, yNorth, zUp, origin):
    """Latitude, longitude (degrees) and altitude (m) of local east/north/up points around an origin [lat lon alt].

    Example: lat, lon, alt = local2latlon(100, 200, 10, [48, 11, 500])
    """
    o = _origin(origin)
    return enu2geodetic(xEast, yNorth, zUp, o[0], o[1], o[2], wgs84Ellipsoid())


# ---- orientation helpers ----------------------------------------------------------------------
def _frame(value):
    rf = str(value).upper()
    if rf not in ("NED", "ENU"):
        raise ValueError("Reference frame must be 'NED' or 'ENU'")
    return rf


def _orientations(value):
    """Return parent-to-child rotation matrices (n,3,3) from a (3,3,n) stack or n-by-4 frame-rotation quaternions."""
    arr = real(value, "orientations")
    if (arr.ndim == 2 and arr.shape[1] == 4) or (arr.ndim == 1 and arr.size == 4):
        rows = np.atleast_2d(arr)
        point = quat2rotm(rows)
        point = point[None] if rows.shape[0] == 1 else np.moveaxis(point, 2, 0)
        return point.transpose(0, 2, 1)
    if arr.ndim == 2 and arr.shape == (3, 3):
        return arr[None]
    if arr.ndim == 3 and arr.shape[:2] == (3, 3):
        return np.moveaxis(arr, 2, 0)
    raise ValueError("orientations must be 3-by-3(-by-n) rotation matrices or n-by-4 quaternions")


def _normalize_rows(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("Readings must be nonzero")
    return v / n


def ecompass(accelerometerReading, magnetometerReading, orientationFormat="quaternion", ReferenceFrame="NED"):
    """Orientation from accelerometer and magnetometer rows, as quaternions (n-by-4) or 3-by-3-by-n rotation matrices.

    The accelerometer reading points down at rest (reading = gravity - acceleration). Matrices rotate parent (NED or ENU
    magnetic) coordinates into sensor coordinates; quaternions are the matching frame rotations [w x y z].

    Example: ecompass([[0, 0, 9.81]], [[20, 0, 40]], "rotmat")
    """
    acc = _normalize_rows(np.atleast_2d(real(accelerometerReading, "accelerometerReading")))
    mag = np.atleast_2d(real(magnetometerReading, "magnetometerReading"))
    if acc.shape != mag.shape or acc.shape[1] != 3:
        raise ValueError("Both readings must be n-by-3 and of equal size")
    fmt, rf = str(orientationFormat).lower(), _frame(ReferenceFrame)
    mats = []
    for a, m in zip(acc, mag):
        if rf == "NED":
            east = np.cross(a, m)
            if np.linalg.norm(east) < 1e-12 * np.linalg.norm(m):
                raise ValueError("Magnetometer and accelerometer readings are parallel")
            east /= np.linalg.norm(east)
            north = np.cross(east, a)
            mats.append(np.column_stack((north / np.linalg.norm(north), east, a)))
        else:
            up = -a
            north = m - np.dot(m, up) * up
            if np.linalg.norm(north) < 1e-12 * np.linalg.norm(m):
                raise ValueError("Magnetometer and accelerometer readings are parallel")
            north /= np.linalg.norm(north)
            mats.append(np.column_stack((np.cross(north, up), north, up)))
    stack = np.array(mats)
    if fmt == "rotmat":
        return stack[0] if len(stack) == 1 else np.moveaxis(stack, 0, 2)
    if fmt != "quaternion":
        raise ValueError("orientationFormat must be 'quaternion' or 'rotmat'")
    return np.atleast_2d(rotm2quat(np.moveaxis(stack.transpose(0, 2, 1), 0, 2)))


def compassAngle(orientations, RF="NED"):
    """Compass angle in radians in [0, 2*pi): heading of the sensor x-axis measured from north towards east.

    orientations are parent-to-child rotation matrices (3-by-3-by-n) or n-by-4 frame-rotation quaternions; for ENU
    the heading is still taken from north towards east.

    Example: compassAngle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    """
    rf = _frame(RF)
    stack = _orientations(orientations)
    x_parent = stack[:, 0, :]
    east, north = (x_parent[:, 0], x_parent[:, 1]) if rf == "ENU" else (x_parent[:, 1], x_parent[:, 0])
    angle = np.arctan2(east, north) % (2 * np.pi)
    return float(angle[0]) if len(angle) == 1 else angle[:, None]


def gravitydir(orientations, RF="NED"):
    """Unit gravity direction (pointing down) in sensor coordinates, one row per orientation.

    Example: gravitydir([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    """
    rf = _frame(RF)
    stack = _orientations(orientations)
    down = np.array([0.0, 0.0, 1.0 if rf == "NED" else -1.0])
    out = stack @ down
    return out[0] if len(out) == 1 else out


def linaccel(orientations, accReadings, RF="NED"):
    """Linear acceleration in the parent frame: gravity minus the reading rotated into the parent frame (m/s^2).

    The reading is gravity-referenced (it equals gravity at rest, zero in free fall), with g = 9.81.

    Example: linaccel([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1, 1, 1])
    """
    rf = _frame(RF)
    stack = _orientations(orientations)
    acc = np.atleast_2d(real(accReadings, "accReadings"))
    if acc.shape != (len(stack), 3):
        raise ValueError("accReadings must be n-by-3 with one row per orientation")
    parent = np.einsum("nji,nj->ni", stack, acc)
    gravity = np.array([0.0, 0.0, _G if rf == "NED" else -_G])
    out = gravity - parent
    return out[0] if len(out) == 1 else out


def headingFromXY(path):
    """Heading in radians (atan2 of consecutive point differences) at each path point; the last repeats the previous.

    Example: headingFromXY([[0, 0], [1, 0], [1, 1]])
    """
    p = real(path, "path")
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 2:
        raise ValueError("path must be an N-by-2 array with at least two points")
    d = np.diff(p, axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    return np.append(h, h[-1])[:, None]


def lookangles(recPos, satPos, maskAngle=10, maskAzimuthEdges=None):
    """Azimuth and elevation (degrees) of ECEF satellite positions from a receiver [lat lon alt], plus visibility.

    Azimuth runs clockwise from north. maskAngle is one elevation threshold or one per azimuth sector; sector edges
    default to equal sectors (maskAzimuthEdges are the sector start angles, sorted).

    Example: az, el, vis = lookangles([0, 0, 0], [[26600000, 0, 0], [0, 26600000, 0]])
    """
    rec = real(recPos, "recPos").ravel()
    sats = np.atleast_2d(real(satPos, "satPos"))
    if rec.size != 3 or sats.shape[1] != 3 or abs(rec[0]) > 90:
        raise ValueError("recPos must be [lat lon alt]; satPos must be n-by-3")
    n, e, d = ecef2ned(sats[:, 0], sats[:, 1], sats[:, 2], rec[0], rec[1], rec[2], wgs84Ellipsoid())
    n, e, d = np.asarray(n), np.asarray(e), np.asarray(d)
    az = np.rad2deg(np.arctan2(e, n)) % 360
    el = np.rad2deg(np.arctan2(-d, np.hypot(n, e)))
    mask = real(maskAngle, "maskAngle").ravel()
    if np.any(mask < 0) or np.any(mask > 90):
        raise ValueError("maskAngle must lie in [0, 90] degrees")
    if mask.size == 1:
        limit = np.full(len(az), mask[0])
    else:
        edges = (np.arange(mask.size) * 360.0 / mask.size if maskAzimuthEdges is None
                 else np.sort(real(maskAzimuthEdges, "maskAzimuthEdges").ravel()))
        if edges.size != mask.size:
            raise ValueError("maskAzimuthEdges needs one start angle per mask angle")
        limit = mask[np.clip(np.searchsorted(edges, az, side="right") - 1, 0, mask.size - 1)]
    return az, el, el >= limit


def _allan_points(n, m, fs):
    limit = (n - 1) / 2
    if m is None or (isinstance(m, str) and m.lower() == "octave"):
        top = int(np.floor(np.log2(limit)))
        return 2 ** np.arange(top + 1)
    if isinstance(m, str) and m.lower() == "decade":
        return 10 ** np.arange(int(np.floor(np.log10(limit))) + 1)
    points = np.atleast_1d(real(m, "m")).astype(float)
    if np.any(points < 1) or np.any(points != np.round(points)) or np.any(points >= limit) or np.any(np.diff(points) <= 0):
        raise ValueError("m must be ascending integers below (N-1)/2")
    return points.astype(int)


def allanvar(Omega, m=None, fs=1):
    """Overlapped Allan variance of rate data at averaging factors m (default octaves); returns (avar, tau).

    The data are integrated to angle, then second differences at lag m give avar = mean(d^2) / (2 tau^2) with tau = m/fs.
    Columns are processed independently. m may be integers, 'octave' or 'decade'.

    Example: avar, tau = allanvar([0.1, -0.2, 0.05, 0.3, -0.1, 0.0, 0.2, -0.3, 0.1, 0.05], [1, 2])
    """
    data = real(Omega, "Omega")
    vector = data.ndim == 1
    data = data[:, None] if vector else data
    if data.ndim != 2 or data.shape[0] < 4:
        raise ValueError("Omega must be a vector or matrix with at least 4 samples")
    rate = scalar(fs, "fs")
    if rate <= 0:
        raise ValueError("fs must be positive")
    n = data.shape[0]
    points = _allan_points(n, m, rate)
    theta = np.cumsum(data, axis=0) / rate
    avar = np.empty((len(points), data.shape[1]))
    for i, k in enumerate(points):
        k = int(k)
        second = theta[2 * k:] - 2 * theta[k:-k] + theta[:-2 * k]
        tau = k / rate
        avar[i] = np.sum(second ** 2, axis=0) / (2 * tau * tau * (n - 2 * k))
    tau_out = points / rate
    return (avar[:, 0], tau_out) if vector else (avar, tau_out)


def numeric_nav_m32():
    # constvel, constveljac, constacc, constaccjac and constturn also exist in comms_radar_m32 and are
    # left out of the aggregator; they stay importable here (with noise inputs) and are covered by tests.
    return (constturnjac,
            cvmeas, cvmeasjac, cameas, cameasjac, ctmeas, ctmeasjac,
            latlon2local, local2latlon, ecompass, compassAngle, gravitydir, linaccel, headingFromXY,
            lookangles, allanvar)
