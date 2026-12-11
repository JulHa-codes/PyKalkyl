"""Recursive nonlinear state estimators (extended and unscented Kalman filters, particle filter).

A filter is a dictionary that holds the user callbacks, the noise settings and the current estimate.
predict and correct never modify their argument; they return the estimate together with an updated copy.
"""

import numpy as np

from .control_util_m34 import as_float, as_int, as_matrix, as_vector, check_options


def _callable(fcn, name):
    if not callable(fcn):
        raise TypeError(f"{name} must be a callable")
    return fcn


def _call_vec(fcn, x, extra, name):
    value = np.asarray(fcn(x, *extra), dtype=float)
    if value.dtype.kind not in "f" or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must return finite real values")
    return value.reshape(-1)


def _cov(value, n, name, default):
    if value is None:
        return default * np.eye(n)
    arr = np.asarray(value, dtype=float)
    if arr.size == 1:
        return float(arr.item()) * np.eye(n)
    if arr.ndim == 1 and arr.size == n:
        return np.diag(arr)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must be a scalar, a vector of variances or an {n}-by-{n} matrix")
    if not np.allclose(arr, arr.T) or np.linalg.eigvalsh((arr + arr.T) / 2)[0] < -1e-12 * max(1.0, np.abs(arr).max()):
        raise ValueError(f"{name} must be symmetric positive semidefinite")
    return (arr + arr.T) / 2


def _column(v):
    return np.asarray(v, dtype=float).reshape(-1, 1)


def _jacobian(fcn, x, extra, name):
    base = _call_vec(fcn, x, extra, name)
    jac = np.zeros((base.size, x.size))
    for i in range(x.size):
        step = 1e-6 * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += step
        xm[i] -= step
        jac[:, i] = (_call_vec(fcn, xp, extra, name) - _call_vec(fcn, xm, extra, name)) / (2 * step)
    return jac, base


_KINDS = ("extendedKalmanFilter", "unscentedKalmanFilter", "particleFilter")


def _check_filter(flt, kinds=_KINDS):
    if not isinstance(flt, dict) or flt.get("Type") not in kinds:
        raise TypeError("Supply a filter created by extendedKalmanFilter, unscentedKalmanFilter or particleFilter")
    return flt


def _gaussian_filter(kind, f, h, x0, P0, Q, R, **extra):
    x = as_vector(x0, "InitialState")
    n = x.size
    return {"Type": kind, "StateTransitionFcn": _callable(f, "StateTransitionFcn"),
            "MeasurementFcn": _callable(h, "MeasurementFcn"), "State": _column(x),
            "StateCovariance": _cov(P0, n, "StateCovariance", 1.0),
            "ProcessNoise": _cov(Q, n, "ProcessNoise", 1.0), "MeasurementNoise": None if R is None else R, **extra}


def _measurement_noise(flt, m):
    r = flt["MeasurementNoise"]
    return _cov(r, m, "MeasurementNoise", 1.0)


def extendedKalmanFilter(StateTransitionFcn, MeasurementFcn, InitialState, StateCovariance=None, ProcessNoise=None,
                         MeasurementNoise=None, StateTransitionJacobianFcn=None, MeasurementJacobianFcn=None):
    """Create an extended Kalman filter with additive process and measurement noise.

    StateTransitionFcn(x, ...) returns the next state and MeasurementFcn(x, ...) the expected measurement.
    Jacobians are evaluated by central differences unless the optional Jacobian callbacks are supplied.
    StateCovariance, ProcessNoise and MeasurementNoise accept a scalar, a vector of variances or a matrix
    (default 1). Returns a dictionary for predict and correct.

    Example: ekf = extendedKalmanFilter(lambda x: [0.9*x[0]], lambda x: [x[0]], [1.0])
    """
    for name, fcn in (("StateTransitionJacobianFcn", StateTransitionJacobianFcn),
                      ("MeasurementJacobianFcn", MeasurementJacobianFcn)):
        if fcn is not None:
            _callable(fcn, name)
    return _gaussian_filter("extendedKalmanFilter", StateTransitionFcn, MeasurementFcn, InitialState, StateCovariance,
                            ProcessNoise, MeasurementNoise, StateTransitionJacobianFcn=StateTransitionJacobianFcn,
                            MeasurementJacobianFcn=MeasurementJacobianFcn)


def unscentedKalmanFilter(StateTransitionFcn, MeasurementFcn, InitialState, StateCovariance=None, ProcessNoise=None,
                          MeasurementNoise=None, Alpha=1e-3, Beta=2.0, Kappa=0.0):
    """Create an unscented Kalman filter with additive process and measurement noise.

    Sigma points follow the scaled unscented transform with spread Alpha, prior knowledge Beta (2 is optimal
    for Gaussian states) and secondary scaling Kappa. Callbacks and covariance arguments behave as in
    extendedKalmanFilter. Returns a dictionary for predict and correct.

    Example: ukf = unscentedKalmanFilter(lambda x: [0.9*x[0]], lambda x: [x[0]], [1.0], Alpha=0.5)
    """
    alpha = as_float(Alpha, "Alpha")
    if not 0 < alpha <= 1:
        raise ValueError("Alpha must lie in (0, 1]")
    return _gaussian_filter("unscentedKalmanFilter", StateTransitionFcn, MeasurementFcn, InitialState, StateCovariance,
                            ProcessNoise, MeasurementNoise, Alpha=alpha, Beta=as_float(Beta, "Beta"),
                            Kappa=as_float(Kappa, "Kappa"))


def particleFilter(StateTransitionFcn, MeasurementLikelihoodFcn, NumParticles=1000, InitialMean=0.0,
                   InitialCovariance=1.0, ProcessNoise=0.0, ResamplingThreshold=0.5, seed=0):
    """Create a bootstrap particle filter with Gaussian initial particles and additive process noise.

    StateTransitionFcn(x, ...) maps one particle to its successor; MeasurementLikelihoodFcn(x, y, ...)
    returns the nonnegative likelihood of the measurement y for the particle x. Systematic resampling
    happens whenever the effective sample size falls below ResamplingThreshold*NumParticles. All random draws
    derive from seed, so results are reproducible. Returns a dictionary for predict and correct.

    Example: pf = particleFilter(lambda x: 0.9*x, lambda x, y: 1.0, 50, [0.0], 1.0, 0.1, 0.5, 3)
    """
    count = as_int(NumParticles, 1, "NumParticles")
    mean = as_vector(InitialMean, "InitialMean")
    n = mean.size
    cov = _cov(InitialCovariance, n, "InitialCovariance", 1.0)
    noise = _cov(ProcessNoise, n, "ProcessNoise", 0.0)
    thr = as_float(ResamplingThreshold, "ResamplingThreshold")
    if not 0 <= thr <= 1:
        raise ValueError("ResamplingThreshold must lie in [0, 1]")
    seed = as_int(seed, 0, "seed")
    rng = np.random.default_rng([seed, 0])
    particles = rng.multivariate_normal(mean, cov, size=count, method="eigh").T
    flt = {"Type": "particleFilter", "StateTransitionFcn": _callable(StateTransitionFcn, "StateTransitionFcn"),
           "MeasurementLikelihoodFcn": _callable(MeasurementLikelihoodFcn, "MeasurementLikelihoodFcn"),
           "Particles": particles, "Weights": np.full(count, 1.0 / count), "ProcessNoise": noise,
           "ResamplingThreshold": thr, "Seed": seed, "Step": 0}
    return _particle_summary(flt)


def _particle_summary(flt):
    w, p = flt["Weights"], flt["Particles"]
    mean = p @ w
    dev = p - mean[:, None]
    cov = (dev * w) @ dev.T
    flt = dict(flt)
    flt["State"], flt["StateCovariance"] = _column(mean), cov
    return flt


def _sigma_points(x, p, alpha, beta, kappa):
    n = x.size
    lam = alpha ** 2 * (n + kappa) - n
    scale = n + lam
    try:
        root = np.linalg.cholesky(scale * (p + 1e-14 * np.eye(n) * max(1.0, np.trace(p))))
    except np.linalg.LinAlgError:
        raise ValueError("The state covariance is not positive definite") from None
    pts = np.column_stack([x] + [x + root[:, i] for i in range(n)] + [x - root[:, i] for i in range(n)])
    wm = np.full(2 * n + 1, 0.5 / scale)
    wc = wm.copy()
    wm[0] = lam / scale
    wc[0] = lam / scale + 1 - alpha ** 2 + beta
    return pts, wm, wc


def predict(filter, *args):
    """Advance a filter by one time step using its state-transition model.

    Extra arguments are forwarded to the StateTransitionFcn after the state. Returns the predicted state
    (column), its covariance and an updated copy of the filter; the input dictionary is not modified.

    Example: x, P, ekf = predict(extendedKalmanFilter(lambda x: [0.9*x[0]], lambda x: [x[0]], [1.0]))
    """
    flt = _check_filter(filter)
    new = dict(flt)
    if flt["Type"] == "particleFilter":
        rng = np.random.default_rng([flt["Seed"], flt["Step"] + 1])
        p = flt["Particles"]
        moved = np.column_stack([_call_vec(flt["StateTransitionFcn"], p[:, i], args, "StateTransitionFcn")
                                 for i in range(p.shape[1])])
        if moved.shape != p.shape:
            raise ValueError("StateTransitionFcn must return a state of the same size")
        if np.any(flt["ProcessNoise"]):
            moved = moved + rng.multivariate_normal(np.zeros(p.shape[0]), flt["ProcessNoise"], size=p.shape[1],
                                                    method="eigh").T
        new["Particles"], new["Step"] = moved, flt["Step"] + 1
        new = _particle_summary(new)
        return new["State"], new["StateCovariance"], new
    x, p, q = flt["State"].ravel(), flt["StateCovariance"], flt["ProcessNoise"]
    f = flt["StateTransitionFcn"]
    if flt["Type"] == "extendedKalmanFilter":
        jac = flt["StateTransitionJacobianFcn"]
        if jac is None:
            fx, xn = _jacobian(f, x, args, "StateTransitionFcn")
        else:
            fx, xn = as_matrix(jac(x, *args), "State transition Jacobian"), _call_vec(f, x, args, "StateTransitionFcn")
        if fx.shape != (x.size, x.size):
            raise ValueError("The state-transition Jacobian must be square in the state dimension")
        pn = fx @ p @ fx.T + q
    else:
        pts, wm, wc = _sigma_points(x, p, flt["Alpha"], flt["Beta"], flt["Kappa"])
        moved = np.column_stack([_call_vec(f, pts[:, i], args, "StateTransitionFcn") for i in range(pts.shape[1])])
        if moved.shape[0] != x.size:
            raise ValueError("StateTransitionFcn must return a state of the same size")
        xn = moved @ wm
        dev = moved - xn[:, None]
        pn = (dev * wc) @ dev.T + q
    if xn.size != x.size:
        raise ValueError("StateTransitionFcn must return a state of the same size")
    new["State"], new["StateCovariance"] = _column(xn), (pn + pn.T) / 2
    return new["State"], new["StateCovariance"], new


def correct(filter, y, *args):
    """Update a filter with a measurement y.

    Extra arguments are forwarded to the measurement callback after the state (and, for particle filters,
    after the measurement). Kalman-type filters use the Joseph form for the covariance. Returns the corrected
    state (column), its covariance and an updated copy of the filter.

    Example: x, P, ekf = correct(extendedKalmanFilter(lambda x: [x[0]], lambda x: [x[0]], [0.0]), [1.0])
    """
    flt = _check_filter(filter)
    meas = as_vector(y, "y")
    new = dict(flt)
    if flt["Type"] == "particleFilter":
        p = flt["Particles"]
        like = np.array([float(np.asarray(flt["MeasurementLikelihoodFcn"](p[:, i], meas if meas.size > 1 else meas[0],
                                                                         *args)).item()) for i in range(p.shape[1])])
        if not np.all(np.isfinite(like)) or np.any(like < 0):
            raise ValueError("MeasurementLikelihoodFcn must return finite nonnegative values")
        w = flt["Weights"] * like
        total = w.sum()
        if total <= 0:
            raise ValueError("All particle likelihoods are zero; the measurement is inconsistent with the particles")
        w = w / total
        if 1.0 / np.sum(w ** 2) < flt["ResamplingThreshold"] * w.size:
            rng = np.random.default_rng([flt["Seed"], flt["Step"] + 1, 1])
            positions = (rng.random() + np.arange(w.size)) / w.size
            index = np.minimum(np.searchsorted(np.cumsum(w), positions), w.size - 1)
            p, w = p[:, index], np.full(w.size, 1.0 / w.size)
        new.update(Particles=p, Weights=w, Step=flt["Step"] + 1)
        new = _particle_summary(new)
        return new["State"], new["StateCovariance"], new
    x, pc = flt["State"].ravel(), flt["StateCovariance"]
    h = flt["MeasurementFcn"]
    if flt["Type"] == "extendedKalmanFilter":
        jac = flt["MeasurementJacobianFcn"]
        if jac is None:
            hx, zhat = _jacobian(h, x, args, "MeasurementFcn")
        else:
            hx, zhat = as_matrix(jac(x, *args), "Measurement Jacobian"), _call_vec(h, x, args, "MeasurementFcn")
        if zhat.size != meas.size or hx.shape != (meas.size, x.size):
            raise ValueError("The measurement size does not match MeasurementFcn")
        r = _measurement_noise(flt, meas.size)
        s = hx @ pc @ hx.T + r
        gain = np.linalg.solve(s, hx @ pc).T
        xn = x + gain @ (meas - zhat)
        ikh = np.eye(x.size) - gain @ hx
        pn = ikh @ pc @ ikh.T + gain @ r @ gain.T
    else:
        pts, wm, wc = _sigma_points(x, pc, flt["Alpha"], flt["Beta"], flt["Kappa"])
        z = np.column_stack([_call_vec(h, pts[:, i], args, "MeasurementFcn") for i in range(pts.shape[1])])
        if z.shape[0] != meas.size:
            raise ValueError("The measurement size does not match MeasurementFcn")
        zhat = z @ wm
        dz, dx = z - zhat[:, None], pts - x[:, None]
        r = _measurement_noise(flt, meas.size)
        s = (dz * wc) @ dz.T + r
        pxz = (dx * wc) @ dz.T
        gain = np.linalg.solve(s, pxz.T).T
        xn = x + gain @ (meas - zhat)
        pn = pc - gain @ s @ gain.T
    new["State"], new["StateCovariance"] = _column(xn), (pn + pn.T) / 2
    return new["State"], new["StateCovariance"], new
