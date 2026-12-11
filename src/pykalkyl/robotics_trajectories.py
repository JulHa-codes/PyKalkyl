"""Polynomial joint paths and rigid-body trajectory interpolation."""

from math import factorial

import numpy as np

from .catalog import _integer
from .control import _vector
from .robotics_transforms import _homogeneous, _orthogonal, _real, _stack


def _waypoints(values, minimum=2):
    points = np.atleast_2d(_real(values, "Waypoints"))
    if points.ndim != 2 or not points.shape[0] or points.shape[1] < minimum:
        raise ValueError(f"Supply at least {minimum} waypoint columns")
    return points


def _times(t, label):
    return _vector(_real(t, label), label, kinds="iuf")


def _boundaries(t, label, length):
    bounds = _times(t, label)
    if bounds.size != length or np.any(np.diff(bounds) <= 0):
        raise ValueError(f"{label} must contain {length} strictly increasing times")
    return bounds


def _samples(times, bounds):
    t = _times(times, "Sample times")
    if np.any((t < bounds[0]) | (t > bounds[-1])):
        raise ValueError("Sample times must lie within the trajectory interval")
    return t


def _conditions(value, shape, label):
    if value is None:
        return np.zeros(shape)
    values = np.atleast_2d(_real(value, label))
    if values.shape != shape:
        raise ValueError(f"{label} must have the shape of wayPoints")
    return values


def _pp(spline):
    c = spline.c.transpose(1, 2, 0)
    pieces, dimensions, order = c.shape
    return {"form": "pp", "breaks": spline.x.copy(), "coefs": c.reshape(-1, order),
            "pieces": pieces, "order": order, "dim": dimensions}


def _evaluate(spline, t, return_pp):
    result = tuple(spline(t, nu=i).T for i in range(3))
    return (*result, _pp(spline)) if return_pp else result


def _polynomial(wayPoints, timePoints, tSamples, velocity, acceleration, degree, return_pp):
    from scipy.interpolate import BPoly, PPoly

    points = _waypoints(wayPoints)
    knots = _boundaries(timePoints, "Waypoint times", points.shape[1])
    t = _samples(tSamples, knots)
    derivatives = [points.T, _conditions(velocity, points.shape, "Velocity constraint").T]
    if degree == 5:
        derivatives.append(_conditions(acceleration, points.shape, "Acceleration constraint").T)
    bernstein = BPoly.from_derivatives(knots, [list(data) for data in zip(*derivatives)])
    return _evaluate(PPoly.from_bernstein_basis(bernstein), t, return_pp)


def cubicpolytraj(wayPoints, timePoints, tSamples, *, VelocityBoundaryCondition=None, return_pp=False):
    """Interpolate waypoint columns with cubic position/velocity constraints.

    Velocities at waypoints default to zero. Return position, velocity and
    acceleration matrices, with an optional piecewise polynomial dictionary.

    Example: q, qd, qdd = cubicpolytraj([0, 2], [0, 1], [0, 0.5, 1])
    """
    return _polynomial(wayPoints, timePoints, tSamples, VelocityBoundaryCondition, None, 3, return_pp)


def quinticpolytraj(wayPoints, timePoints, tSamples, *, VelocityBoundaryCondition=None,
                    AccelerationBoundaryCondition=None, return_pp=False):
    """Interpolate waypoint columns with quintic position, velocity and acceleration constraints.

    Derivatives at waypoints default to zero. Optional fourth output is a
    piecewise polynomial dictionary in ascending intervals.

    Example: q, qd, qdd = quinticpolytraj([0, 2], [0, 1], [0, 0.5, 1])
    """
    return _polynomial(wayPoints, timePoints, tSamples, VelocityBoundaryCondition,
                       AccelerationBoundaryCondition, 5, return_pp)


def _segment_values(value, dimensions, segments, label):
    values = _real(value, label)
    if values.size == 1:
        return np.full(segments, values.item())
    if values.shape == (dimensions, segments) and np.all(values == values[0]):
        return values[0]
    if values.shape in ((segments,), (1, segments)):
        return values.reshape(-1)
    raise ValueError(f"Supply a shared scalar or one {label} value per segment")


def trapveltraj(wayPoints, numSamples, *, EndTime=2., AccelTime=None, return_pp=False):
    """Generate a synchronized trapezoidal trajectory through waypoint columns.

    EndTime is each segment duration and AccelTime is the shared acceleration
    time per segment. Both accept scalars or segment vectors. The PyKalkyl
    defaults are two seconds per segment and acceleration over one third
    of each segment. Returns q, qd, qdd and sample times.

    Example: q, qd, qdd, t = trapveltraj([[0, 1, 3], [0, 3, 0]], 11)
    """
    from scipy.interpolate import PPoly

    points = _waypoints(wayPoints)
    dims, count = points.shape
    end = _segment_values(EndTime, dims, count - 1, "EndTime")
    accel = end / 3 if AccelTime is None else _segment_values(AccelTime, dims, count - 1, "AccelTime")
    if np.any((accel <= 0) | (accel > end / 2)):
        raise ValueError("Each acceleration time must be positive and at most half its segment duration")
    elapsed = 0.
    breaks = [elapsed]
    coefs = []
    for start, stop, duration, ramp in zip(points.T[:-1], points.T[1:], end, accel):
        velocity = (stop - start) / (duration - ramp)
        acceleration = velocity / ramp
        zero = np.zeros(dims)
        after_accel = start + 0.5 * velocity * ramp
        before_decel = stop - 0.5 * velocity * ramp
        coefs.append([0.5 * acceleration, zero, start])
        breaks.append(elapsed + ramp)
        if duration > 2 * ramp:
            coefs.append([zero, velocity, after_accel])
            breaks.append(elapsed + duration - ramp)
        coefs.append([-0.5 * acceleration, velocity, before_decel])
        elapsed += duration
        breaks.append(elapsed)
    spline = PPoly(np.array(coefs).transpose(1, 0, 2), breaks)
    t = np.linspace(0, elapsed, _integer(numSamples, 2, "Number of samples"))
    sampled = (*_evaluate(spline, t, False), t)
    return (*sampled, _pp(spline)) if return_pp else sampled


def bsplinepolytraj(controlPoints, tInterval, tSamples, *, return_pp=False):
    """Sample an open uniform cubic B-spline defined by at least four control columns.

    The curve interpolates the two endpoint controls. Returns position,
    velocity and acceleration and optionally its piecewise power form.

    Example: q, qd, qdd = bsplinepolytraj([[0, 1, 2, 3], [0, 2, 2, 0]], [0, 1], [0, 0.5, 1])
    """
    from scipy.interpolate import BSpline, PPoly

    controls = _waypoints(controlPoints, 4)
    interval = _boundaries(tInterval, "Time interval", 2)
    t = _samples(tSamples, interval)
    edges = np.linspace(*interval, num=controls.shape[1] - 2)
    knots = np.r_[np.repeat(edges[0], 3), edges, np.repeat(edges[-1], 3)]
    basis = BSpline(knots, controls.T, 3)
    if not return_pp:
        return tuple(basis(t, nu=i).T for i in range(3))
    coefficients = [basis(edges[:-1], nu=i) / factorial(i) for i in range(3, -1, -1)]
    return _evaluate(PPoly(coefficients, edges), t, True)


def _timing(tInterval, tSamples, scaling):
    interval = _boundaries(tInterval, "Time interval", 2)
    t = _samples(tSamples, interval)
    length = interval[1] - interval[0]
    if scaling is None:
        return (t - interval[0]) / length, np.full(t.size, 1 / length), np.zeros(t.size)
    scaling = _real(scaling, "TimeScaling")
    if scaling.shape != (3, t.size) or np.any((scaling[0] < 0) | (scaling[0] > 1)):
        raise ValueError("TimeScaling must be 3-by-number of samples, with position in [0, 1]")
    return scaling


def _rotate(r0, rf, s, sd, sdd):
    from scipy.spatial.transform import Rotation

    rotation_vector = Rotation.from_matrix(rf @ r0.T).as_rotvec()
    frames = Rotation.from_rotvec(s[:, None] * rotation_vector).as_matrix() @ r0
    velocities = rotation_vector[:, None] * sd
    accelerations = rotation_vector[:, None] * sdd
    return np.moveaxis(frames, 0, 2), velocities, accelerations


def rottraj(r0, rF, tInterval, tSamples, *, TimeScaling=None):
    """Interpolate a shortest rotation between two 3-by-3 orientations.

    Returns a matrix stack and angular velocity/acceleration in base axes.
    Optional TimeScaling has position, rate and acceleration rows.

    Example: R, omega, alpha = rottraj(eye(3), eul2rotm([1, 0, 0]), [0, 2], [0, 1, 2])
    """
    start, end = (_orthogonal(_stack(x, (3,), "Orientation")) for x in (r0, rF))
    if start.ndim != 2 or end.ndim != 2:
        raise ValueError("Supply one 3-by-3 orientation at each endpoint")
    return _rotate(start, end, *_timing(tInterval, tSamples, TimeScaling))


def transformtraj(T0, TF, tInterval, tSamples, *, TimeScaling=None):
    """Interpolate 3-D orientations and translations along a common time scale.

    Returns a third-axis stack of homogeneous transforms and two 6-by-N
    arrays with angular components followed by linear components.

    Example: T, v, a = transformtraj(eye(4), trvec2tform([1, 2, 3]), [0, 2], [0, 1, 2])
    """
    start, end = (_homogeneous(x) for x in (T0, TF))
    if start.shape != (4, 4) or end.shape != (4, 4):
        raise ValueError("Supply two 4-by-4 rigid transforms")
    s, sd, sdd = _timing(tInterval, tSamples, TimeScaling)
    frames, omega, alpha = _rotate(start[:3, :3], end[:3, :3], s, sd, sdd)
    delta = (end[:3, 3] - start[:3, 3])[:, None]
    result = np.zeros((4, 4, s.size))
    result[:3, :3] = frames
    result[:3, 3] = start[:3, 3, None] + delta * s
    result[3, 3] = 1.
    return result, np.vstack((omega, delta * sd)), np.vstack((alpha, delta * sdd))
