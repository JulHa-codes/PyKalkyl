"""M28 control, robust-control and MPC-helper commands."""

import numpy as np

from .constrained_optimization import _count, _outputs
from .control import TransferFunction
from .control_core_m28 import (_Gain, _crossings, _extremum, _hinf, _is_stable_loop, _mimo_grid,
                               _siso_coefficients, _split_model)
from .linear_systems import StateSpace, _matrix, _state, freqresp, ss
from .optimization import _finite_scalar, _positive_scalar
from .system_design import lqr, tf2ss


def _model(sys):
    if not isinstance(sys, (TransferFunction, StateSpace)):
        raise TypeError("Supply a model created by tf, zpk, ss or c2d")
    return sys


def allmargin(sys):
    """Return all gain and phase margins of a SISO open-loop model as a dictionary.

    Fields: GMFrequency, GainMargin (absolute ratio), PMFrequency, PhaseMargin (degrees),
    DelayMargin (seconds, or sample periods for sampled models) and Stable (closed loop
    under negative unit feedback). Crossings are found exactly from polynomial roots.

    Example: info = allmargin(tf(1, [1, 3, 3, 1]))
    """
    model = _model(sys)
    b, a, dt = _siso_coefficients(model)
    gm_w, gm, pm_w, pm, delay = [], [], [], [], []
    for w in _crossings(b, a, dt, "phase"):
        value = _Gain(b, a, dt).value(w)
        if value.real < 0:
            gm_w.append(w)
            gm.append(1 / abs(value))
    for w in _crossings(b, a, dt, "gain"):
        value = _Gain(b, a, dt).value(w)
        margin = (np.degrees(np.angle(value)) + 360) % 360 - 180
        pm_w.append(w)
        pm.append(margin)
        delay.append(((margin % 360) * np.pi / 180) / (w * (dt if dt else 1)))
    column = lambda values: np.asarray(values, dtype=float).reshape(-1, 1)  # noqa: E731
    return {"GMFrequency": column(gm_w), "GainMargin": column(gm), "PMFrequency": column(pm_w),
            "PhaseMargin": column(pm), "DelayMargin": column(delay),
            "Stable": _is_stable_loop(b, a, dt)}


def getGainCrossover(sys, gain=1):
    """Return the frequencies in rad/s where a SISO model has magnitude equal to gain.

    The default gain is one (0 dB). Roots of the polynomial |N|^2 - gain^2 |D|^2 are
    solved exactly. The result is a sorted column vector, empty if there is no crossing.

    Example: wc = getGainCrossover(tf(10, [1, 1]), 1)
    """
    level = _finite_scalar(gain, "gain")
    if level <= 0:
        raise ValueError("gain must be positive")
    b, a, dt = _siso_coefficients(_model(sys))
    return np.asarray(_crossings(b, a, dt, "gain", level), dtype=float).reshape(-1, 1)


def hinfnorm(sys, tol=1e-8, *, nargout=1):
    """Compute the H-infinity norm (peak singular value) of a stable dense model.

    Returns the norm and the frequency of the peak in rad/s; infinity for an unstable
    or marginally stable model. The peak is found on an adaptive grid with local refinement.

    Example: gain, fpeak = hinfnorm(tf(1, [1, 0.2, 1]), nargout=2)
    """
    count = _count(nargout, 2)
    _finite_scalar(tol, "tol")
    gain, freq = _hinf(_state(_model(sys)))
    return _outputs(count, gain, freq)


def getPeakGain(sys, tol=1e-8, *, nargout=1):
    """Return the peak gain (H-infinity norm) of a dense model and its frequency in rad/s.

    The gain is infinite for an unstable or marginally stable system.

    Example: gpeak, fpeak = getPeakGain(tf(1, [1, 0.2, 1]), nargout=2)
    """
    return hinfnorm(sys, tol, nargout=nargout)


def _transfer_matrix(sys):
    model = _state(_model(sys))
    if model.D.shape[0] != model.D.shape[1]:
        raise ValueError("Passivity analysis requires a square model")
    return model


def _hermitian_min(model, mode):
    def evaluate(w):
        response = np.moveaxis(freqresp(model, w)[0], -1, 0)
        if mode == "input":
            value = response
        else:
            with np.errstate(all="ignore"):
                try:
                    value = np.linalg.inv(response)
                except np.linalg.LinAlgError:
                    return np.full(len(w), np.inf)
        hermitian = (value + np.conj(np.swapaxes(value, -1, -2))) / 2
        return np.linalg.eigvalsh(hermitian)[:, 0]

    grid = _mimo_grid(model)
    finite = np.isfinite(evaluate(grid))
    value, _ = _extremum(evaluate, grid[finite], -1)
    if not model.Ts:
        singular = abs(np.linalg.det(model.D)) == 0
        tail = model.D if mode == "input" else (None if singular else np.linalg.inv(model.D))
        if tail is not None:
            value = min(value, np.linalg.eigvalsh((tail + tail.T) / 2)[0])
    return float(value)


def getPassiveIndex(sys, type="relative"):
    """Return a passivity index of a square dense model.

    'relative' (default) is the peak gain of (I-G)(I+G)^-1: below one means strictly
    passive. 'input' is the largest nu with G - nu*I passive; 'output' is the largest
    rho with inv(G) - rho*I passive. Indices are evaluated on an adaptive frequency grid.

    Example: R = getPassiveIndex(tf([1, 1], [1, 2]))
    """
    if type not in ("relative", "input", "output"):
        raise ValueError("type must be 'relative', 'input' or 'output'")
    model = _transfer_matrix(sys)
    if type != "relative":
        return _hermitian_min(model, type)
    size = model.D.shape[0]
    eye = np.eye(size)

    def evaluate(w):
        response = np.moveaxis(freqresp(model, w)[0], -1, 0)
        with np.errstate(all="ignore"):
            try:
                value = (eye - response) @ np.linalg.inv(eye + response)
            except np.linalg.LinAlgError:
                return np.full(len(w), np.inf)
        return np.linalg.svd(value, compute_uv=False)[:, 0]

    grid = _mimo_grid(model)
    peak, _ = _extremum(evaluate, grid, 1)
    if not model.Ts:
        edge = (eye - model.D) @ np.linalg.inv(eye + model.D) if abs(np.linalg.det(eye + model.D)) > 1e-14 else None
        if edge is not None:
            peak = max(peak, np.linalg.svd(edge, compute_uv=False)[0])
    return float(peak)


def isPassive(sys, tol=1e-8):
    """Test whether a square dense model is passive (positive real).

    Requires no poles in the open right half-plane (outside the unit disk when sampled)
    and a nonnegative input passivity index, to the tolerance.

    Example: isPassive(tf([1, 1], [1, 2]))
    """
    model = _transfer_matrix(sys)
    tolerance = _finite_scalar(tol, "tol")
    poles = np.linalg.eigvals(model.A) if model.A.size else np.empty(0)
    if model.Ts:
        if np.any(np.abs(poles) > 1 + tolerance):
            return False
    elif np.any(poles.real > tolerance):
        return False
    return bool(_hermitian_min(model, "input") >= -tolerance)


def stabsep(sys):
    """Split a dense state-space model into stable and unstable parts G1 + G2.

    G1 holds the stable modes and the feedthrough, G2 the unstable modes. A real Schur
    decomposition and a Sylvester equation provide the modal split.

    Example: stable, unstable = stabsep(ss([[-1, 0], [0, 2]], [1, 1], [1, 1], 0))
    """
    model = _state(_model(sys))
    if model.Ts:
        keep = lambda re, im: re * re + im * im < 1  # noqa: E731
    else:
        keep = lambda re, im: re < 0  # noqa: E731
    first, second = _split_model(model, keep, feedthrough_first=True)
    return first, second


def freqsep(sys, fcut):
    """Split a dense state-space model by pole frequency into slow and fast parts.

    G1 holds modes with natural frequency below fcut (rad/s); G2 holds the others and the
    feedthrough, so that sys equals G1 + G2. Sampled poles use |log(z)|/Ts.

    Example: slow, fast = freqsep(ss([[-1, 0], [0, -100]], [1, 1], [1, 1], 0), 10)
    """
    model = _state(_model(sys))
    cut = _positive_scalar(fcut, "fcut")
    if model.Ts:
        def keep(re, im):
            with np.errstate(all="ignore"):
                return abs(np.log(complex(re, im))) / model.Ts < cut
    else:
        keep = lambda re, im: np.hypot(re, im) < cut  # noqa: E731
    return _split_model(model, keep, feedthrough_first=False)


def lqry(sys, Q, R, N=None, *, nargout=1):
    """Design a linear-quadratic regulator for the output cost y'Qy + u'Ru + 2y'Nu.

    The output weights are converted to state and input weights and passed to lqr
    (continuous or discrete). Returns K for u = -K x, the Riccati solution and poles.

    Example: K = lqry(ss([[0, 1], [0, 0]], [0, 1], [1, 0], 0), 10, 1)
    """
    model = _state(_model(sys))
    q, r = _matrix(Q, "Q"), _matrix(R, "R")
    p, m = model.D.shape
    n = _matrix(N, "N", column=m == 1) if N is not None and np.size(N) else np.zeros((p, m))
    if q.shape != (p, p) or r.shape != (m, m) or n.shape != (p, m):
        raise ValueError("Q, R and N must match the number of outputs and inputs")
    c, d = model.C, model.D
    state_weight = c.conj().T @ q @ c
    input_weight = r + d.conj().T @ q @ d + d.conj().T @ n + n.conj().T @ d
    cross = c.conj().T @ q @ d + c.conj().T @ n
    return lqr(model, state_weight, input_weight, cross, nargout=nargout)


def lqrd(A, B, Q, R, *args, nargout=1):
    """Design a discrete state-feedback gain for a continuous plant and cost.

    Call lqrd(A, B, Q, R, Ts) or lqrd(A, B, Q, R, N, Ts). The plant is sampled with a
    zero-order hold and the continuous cost is integrated exactly (Van Loan). Returns Kd,
    the discrete Riccati solution and the closed-loop poles.

    Example: Kd = lqrd([[0, 1], [0, 0]], [0, 1], [[1, 0], [0, 0]], 1, 0.1)
    """
    from scipy.linalg import expm

    if len(args) not in (1, 2):
        raise ValueError("Call lqrd(A, B, Q, R, Ts) or lqrd(A, B, Q, R, N, Ts)")
    count = _count(nargout, 3)
    a, b = _matrix(A, "A"), _matrix(B, "B", column=True)
    ts = _positive_scalar(args[-1], "Ts")
    n, m = b.shape
    q, r = _matrix(Q, "Q"), _matrix(R, "R")
    cross = _matrix(args[0], "N", column=m == 1) if len(args) == 2 else np.zeros((n, m))
    if a.shape != (n, n) or q.shape != (n, n) or r.shape != (m, m) or cross.shape != (n, m):
        raise ValueError("A, B, Q, R and N must have compatible dimensions")
    weight = np.block([[q, cross], [cross.conj().T, r]])
    f = np.block([[a, b], [np.zeros((m, n + m))]])
    van_loan = np.block([[-f.conj().T, weight], [np.zeros((n + m, n + m)), f]]) * ts
    exponential = expm(van_loan)
    transition = exponential[n + m:, n + m:]
    discrete_weight = transition.conj().T @ exponential[:n + m, n + m:]
    discrete_weight = (discrete_weight + discrete_weight.conj().T) / 2
    ad, bd = transition[:n, :n], transition[:n, n:]
    return lqr(ss(ad, bd, np.eye(n), np.zeros((n, m)), ts), discrete_weight[:n, :n],
               discrete_weight[n:, n:], discrete_weight[:n, n:], nargout=count)


def lqg(sys, QXU, QWV):
    """Design a continuous LQG regulator from state-feedback and Kalman weights.

    Plant: dx = Ax + Bu + w, y = Cx + Du + v. QXU = [Qx Nxu; Nxu' Ru] weights states and
    controls; QWV = [Qw Nwv; Nwv' Rv] holds the noise covariances. The regulator maps y to u
    with the sign included; close the loop with feedback(sys, reg, 1).

    Example: reg = lqg(ss([[0, 1], [0, -1]], [0, 1], [1, 0], 0), eye(3), eye(3))
    """
    from scipy.linalg import solve_continuous_are

    model = _state(_model(sys))
    if model.Ts:
        raise ValueError("lqg supports continuous-time plants only")
    a, b, c, d = model.A, model.B, model.C, model.D
    n, m = b.shape
    p = c.shape[0]
    wxu, wwv = _matrix(QXU, "QXU"), _matrix(QWV, "QWV")
    if wxu.shape != (n + m, n + m) or wwv.shape != (n + p, n + p):
        raise ValueError("QXU must be (n+m) square and QWV must be (n+p) square")
    qx, nxu, ru = wxu[:n, :n], wxu[:n, n:], wxu[n:, n:]
    qw, nwv, rv = wwv[:n, :n], wwv[:n, n:], wwv[n:, n:]
    s = solve_continuous_are(a, b, qx, ru, s=nxu)
    k = np.linalg.solve(ru, b.conj().T @ s + nxu.conj().T)
    pe = solve_continuous_are(a.conj().T, c.conj().T, qw, rv, s=nwv)
    gain = np.linalg.solve(rv.T, (c @ pe + nwv.conj().T)).T
    regulator = a - b @ k - gain @ c + gain @ d @ k
    return ss(regulator, gain, -k, np.zeros((m, p)))


def thiran(tau, Ts):
    """Design a Thiran all-pass filter approximating a fractional delay of tau seconds.

    Returns a sampled state-space model of order ceil(tau/Ts - 1/2), the smallest order keeping
    the filter stable (stability needs tau/Ts above order - 1/2). tau must exceed Ts/2.

    Example: sys = thiran(0.37, 0.1)
    """
    from scipy.special import comb

    delay, dt = _positive_scalar(tau, "tau"), _positive_scalar(Ts, "Ts")
    d = delay / dt
    order = int(np.ceil(d - 0.5))
    if order < 1:
        raise ValueError("tau must exceed Ts/2")
    k = np.arange(order + 1)
    coefficients = np.empty(order + 1)
    n = np.arange(order + 1)
    for i in k:
        coefficients[i] = (-1) ** i * comb(order, i) * np.prod((d - order + n) / (d - order + i + n))
    a, b, c, dd = tf2ss(coefficients[::-1], coefficients)
    return ss(a, b, c, dd, dt)


def filt(num, den=1, Ts=None):
    """Create a sampled transfer function from coefficients in powers of z^-1.

    Returns a sampled state-space model for H(z) = (b0 + b1 z^-1 + ...)/(a0 + a1 z^-1 + ...).
    Ts must be a positive sample time in seconds.

    Example: sys = filt([1, 0.5], [1, -0.3], 0.1)
    """
    if Ts is None or np.size(Ts) != 1 or float(Ts) <= 0:
        raise ValueError("filt requires a positive sample time Ts")
    b = np.atleast_1d(np.asarray(num, dtype=float)).ravel()
    a = np.atleast_1d(np.asarray(den, dtype=float)).ravel()
    if not (b.size and a.size) or a[0] == 0 or not (np.isfinite(b).all() and np.isfinite(a).all()):
        raise ValueError("Supply finite coefficients with a nonzero leading denominator term")
    length = max(a.size, b.size)
    b, a = np.pad(b, (0, length - b.size)), np.pad(a, (0, length - a.size))
    return ss(*tf2ss(b, a), float(Ts))


def iopzmap(sys):
    """Return (poles, zeros) of a SISO model as columns for plotting on the complex plane.

    Example: p, z = iopzmap(tf([1, 1], [1, 2, 3]))
    """
    from .control_response import pzmap

    return pzmap(_model(sys))


def rlocus(sys, k=None, *, nargout=1):
    """Compute the root locus of a SISO model for 1 + k*L(s) = 0, k >= 0.

    Returns branch roots r (poles by gains, complex) and the gain row vector k. Without k an
    automatic geometric gain grid scaled to the model is used; branches are tracked by
    optimal assignment between neighboring gains.

    Example: r, k = rlocus(tf(1, [1, 1, 0]), [0, 0.1, 0.25, 1], nargout=2)
    """
    from scipy.optimize import linear_sum_assignment

    count = _count(nargout, 2)
    b, a, _ = _siso_coefficients(_model(sys))
    b, a = np.trim_zeros(b, "f"), np.trim_zeros(a, "f")
    if not b.size or a.size < 2:
        raise ValueError("rlocus needs a nonzero numerator and a dynamic denominator")
    if k is None:
        poles, zeros = np.roots(a), np.roots(b)
        points = np.abs(np.r_[poles, zeros])
        scale = points.max() if points.size and points.max() > 0 else 1.0
        kc = scale ** (a.size - b.size) * abs(a[0] / b[0]) if a.size > b.size else abs(a[0] / b[0])
        gains = np.r_[0.0, np.geomspace(1e-3 * kc, 1e3 * kc, 600)]
    else:
        gains = np.asarray(k, dtype=float).ravel()
        if not gains.size or not np.isfinite(gains).all() or np.any(gains < 0):
            raise ValueError("k must be a vector of nonnegative finite gains")
    order = a.size - 1
    padded = np.pad(b, (a.size - b.size, 0)) if b.size <= a.size else None
    if padded is None:
        raise ValueError("rlocus requires a proper model")
    branches = np.full((order, gains.size), np.nan, dtype=complex)
    previous = None
    for j, gain in enumerate(gains):
        polynomial = np.trim_zeros(a + gain * padded, "f")
        found = np.roots(polynomial) if polynomial.size > 1 else np.empty(0)
        values = np.full(order, np.nan, dtype=complex)
        values[:found.size] = found
        if previous is not None:
            mask = np.isfinite(previous)
            cost = np.abs(previous[:, None] - values[None, :])
            cost = np.where(np.isfinite(cost), cost, 1e300)
            rows, columns = linear_sum_assignment(cost)
            arranged = np.empty_like(values)
            arranged[rows] = values[columns]
            values = np.where(mask | np.isfinite(arranged), arranged, np.nan)
        branches[:, j] = values
        previous = np.where(np.isfinite(values), values, previous if previous is not None else values)
    return _outputs(count, branches, gains.reshape(1, -1))


def ncfmargin(P, C, *, nargout=1):
    """Return the normalized coprime factor stability margin of a plant and controller.

    The margin is 1/||[I; C] (I + P C)^-1 [I P]||_inf for negative feedback; values near
    one indicate robustness. Also returns the frequency (rad/s) of the worst case.

    Example: marg = ncfmargin(tf(1, [1, 1]), 2)
    """
    count = _count(nargout, 2)
    plant, ctrl = _state(P if not np.isscalar(P) else ss(float(P))), _state(C if not np.isscalar(C) else ss(float(C)))
    if plant.Ts != ctrl.Ts:
        raise ValueError("Plant and controller must share the same sample time")
    p, m = plant.D.shape
    if ctrl.D.shape != (m, p):
        raise ValueError("Controller channel dimensions must be the transpose of the plant's")

    def evaluate(w):
        gp = np.moveaxis(freqresp(plant, w)[0], -1, 0)
        gc = np.moveaxis(freqresp(ctrl, w)[0], -1, 0)
        eye = np.eye(p)
        with np.errstate(all="ignore"):
            try:
                inner = np.linalg.inv(eye + gp @ gc)
            except np.linalg.LinAlgError:
                return np.full(len(w), np.inf)
        left = np.concatenate((np.broadcast_to(eye, gp.shape[:1] + (p, p)), gc), axis=1)
        right = np.concatenate((np.broadcast_to(eye, gp.shape[:1] + (p, p)), gp), axis=2)
        return np.linalg.svd(left @ inner @ right, compute_uv=False)[:, 0]

    grid = _mimo_grid(plant, ctrl)
    peak, freq = _extremum(evaluate, grid, 1)
    if not plant.Ts:
        eye = np.eye(p)
        try:
            inner = np.linalg.inv(eye + plant.D @ ctrl.D)
            top = np.vstack((eye, ctrl.D)) @ inner @ np.hstack((eye, plant.D))
            edge = np.linalg.svd(top, compute_uv=False)[0]
            if edge > peak:
                peak, freq = edge, np.inf
        except np.linalg.LinAlgError:
            peak = np.inf
    return _outputs(count, 1 / peak if peak else np.inf, freq)


def diskmargin(L, sigma=0, *, C=None):
    """Compute the SISO disk margin of an open-loop model L (or the loop P*C).

    Returns a dictionary with GainMargin [min, max], PhaseMargin (degrees), DiskMargin
    (alpha), LowerBound/UpperBound (equal here), Frequency (rad/s) and Skew. The disk
    margin is 1/||S + (sigma-1)/2||_inf with S = 1/(1+L); sigma = 0 is the balanced case.

    Example: dm = diskmargin(tf(1, [1, 2, 1, 0]))
    """
    skew = _finite_scalar(sigma, "sigma")
    loop = _state(_model(L))
    if C is not None:
        controller = _state(_model(C))
        if controller.Ts != loop.Ts:
            raise ValueError("Plant and controller must share the same sample time")
        loop = _series_siso(controller, loop)
    if loop.D.shape != (1, 1):
        raise ValueError("diskmargin supports SISO loops only")
    b, a, dt = _siso_coefficients(loop)
    if not _is_stable_loop(b, a, dt):
        alpha, freq = 0.0, 0.0
    else:
        gain = _Gain(b, a, dt)

        def evaluate(w):
            response = gain.values(w)
            with np.errstate(all="ignore"):
                return np.abs(1 / (1 + response) + (skew - 1) / 2)

        grid = _mimo_grid(loop)
        peak, freq = _extremum(evaluate, grid, 1)
        if not dt:
            edge = abs(1 / (1 + loop.D[0, 0]) + (skew - 1) / 2)
            if edge > peak:
                peak, freq = edge, np.inf
        alpha = 1 / peak if peak > 0 else np.inf
    if np.isinf(alpha):
        gain_margin, phase = [0.0, np.inf], 90.0
    else:
        low = (2 - alpha * (1 - skew)) / (2 + alpha * (1 + skew))
        denominator = 2 - alpha * (1 + skew)
        high = (2 + alpha * (1 - skew)) / denominator if denominator > 0 else np.inf
        gain_margin = [max(low, 0.0), high]
        if low > 0 and np.isfinite(high):
            centre, radius = (low + high) / 2, (high - low) / 2
            phase = float(np.degrees(np.arcsin(min(radius / centre, 1.0))))
        else:
            phase = 90.0
    return {"GainMargin": np.asarray(gain_margin).reshape(1, 2), "PhaseMargin": phase,
            "DiskMargin": alpha, "LowerBound": alpha, "UpperBound": alpha,
            "Frequency": freq, "Skew": skew}


def _series_siso(first, second):
    from .system_design import series

    return _state(series(first, second))


def makeweight(dcgain, freqmag, hfgain):
    """Create a first-order weighting filter from DC gain, a (frequency, magnitude) point and HF gain.

    The model W(s) = (hf*s + dc*p)/(s + p) has magnitude mag at the given frequency (rad/s);
    mag must lie strictly between dcgain and hfgain, and all gains must be positive.

    Example: W = makeweight(100, [10, 1], 0.1)
    """
    dc, hf = _positive_scalar(dcgain, "dcgain"), _positive_scalar(hfgain, "hfgain")
    pair = np.asarray(freqmag, dtype=float).ravel()
    if pair.size != 2 or pair[0] <= 0 or pair[1] <= 0:
        raise ValueError("freqmag must be [frequency, magnitude] with positive entries")
    w0, mag = pair
    if not min(dc, hf) < mag < max(dc, hf):
        raise ValueError("The magnitude must lie strictly between dcgain and hfgain")
    p = w0 * np.sqrt((mag ** 2 - hf ** 2) / (dc ** 2 - mag ** 2))
    return ss(-p, 1, (dc - hf) * p, hf)


def hasdelay(sys):
    """Test whether a model carries time delays (dense models never do).

    Example: hasdelay(tf(1, [1, 1]))
    """
    _model(sys)
    return False


def hasInternalDelay(sys):
    """Test whether a model has internal delays (dense models never do).

    Example: hasInternalDelay(tf(1, [1, 1]))
    """
    _model(sys)
    return False


def totaldelay(sys):
    """Return the total input/output delay array of a dense model, which is zero.

    Example: delay = totaldelay(tf(1, [1, 1]))
    """
    model = _state(_model(sys))
    return np.zeros(model.D.shape)


def absorbDelay(sys):
    """Return a dense model unchanged because it contains no delays to absorb.

    Example: model = absorbDelay(tf(1, [1, 1]))
    """
    return _model(sys)


def nmodels(sys):
    """Return the number of models in an array; a single dense model counts as one.

    Example: nmodels(tf(1, [1, 1]))
    """
    _model(sys)
    return 1


def isParametric(sys):
    """Test whether a model has tunable parameters (dense models do not).

    Example: isParametric(tf(1, [1, 1]))
    """
    _model(sys)
    return False


def isuncertain(sys):
    """Test whether a model has uncertain elements (dense models do not).

    Example: isuncertain(tf(1, [1, 1]))
    """
    _model(sys)
    return False


def mpcActiveSetSolver(H, f, A, b, Aeq=None, beq=None, iA0=None, opt=None, *, nargout=1):
    """Solve the convex QP min 0.5 x'Hx + f'x s.t. A x <= b, Aeq x = beq by an active-set method.

    H must be symmetric positive definite. Returns x, exitflag (iterations used when
    positive, 0 at the iteration limit, -1 if infeasible), the active inequality flags iA and
    a dictionary of multipliers {'ineqlin', 'eqlin'}. iA0 is a hint of initially active rows.

    Example: x, flag, iA, lam = mpcActiveSetSolver([[1, 0], [0, 1]], [-1, -1], [[1, 1]], [1], nargout=4)
    """
    from scipy.optimize import linprog

    count = _count(nargout, 4)
    h = _matrix(H, "H")
    n = h.shape[0]
    g0 = np.asarray(f, dtype=float).reshape(-1)
    if h.shape != (n, n) or g0.size != n or not np.allclose(h, h.T):
        raise ValueError("H must be square and symmetric with f matching its size")
    if np.linalg.eigvalsh((h + h.T) / 2)[0] <= 0:
        raise ValueError("H must be positive definite")
    a = _matrix(A, "A").reshape(-1, n) if A is not None and np.size(A) else np.zeros((0, n))
    bb = np.asarray(b if b is not None else [], dtype=float).reshape(-1)
    ae = _matrix(Aeq, "Aeq").reshape(-1, n) if Aeq is not None and np.size(Aeq) else np.zeros((0, n))
    be = np.asarray(beq if beq is not None else [], dtype=float).reshape(-1)
    if a.shape[0] != bb.size or ae.shape[0] != be.size:
        raise ValueError("A/b and Aeq/beq must have matching row counts")
    hint = np.zeros(a.shape[0], dtype=bool)
    if iA0 is not None and np.size(iA0):
        hint = np.asarray(iA0).astype(bool).reshape(-1)
        if hint.size != a.shape[0]:
            raise ValueError("iA0 must have one entry per inequality")
    start = linprog(np.zeros(n), A_ub=a if a.size else None, b_ub=bb if a.size else None,
                    A_eq=ae if ae.size else None, b_eq=be if ae.size else None,
                    bounds=[(None, None)] * n, method="highs")
    empty = np.zeros(a.shape[0], dtype=bool)
    if start.status != 0:
        return _outputs(count, np.zeros((n, 1)), -1, empty, {"ineqlin": np.zeros((a.shape[0], 1)),
                                                              "eqlin": np.zeros((ae.shape[0], 1))})
    x = start.x.copy()
    tol = 1e-9
    working = []
    for i in np.flatnonzero(hint):
        if abs(a[i] @ x - bb[i]) <= tol:
            trial = np.vstack((ae, a[working + [i]]))
            if np.linalg.matrix_rank(trial) == trial.shape[0]:
                working.append(int(i))
    lam_in, lam_eq = np.zeros(a.shape[0]), np.zeros(ae.shape[0])
    flag = 0
    for iteration in range(1, 10 * (n + a.shape[0]) + 50):
        grad = h @ x + g0
        w = np.vstack((ae, a[working])) if (ae.size or working) else np.zeros((0, n))
        size = w.shape[0]
        kkt = np.block([[h, w.T], [w, np.zeros((size, size))]])
        solution = np.linalg.lstsq(kkt, np.r_[-grad, np.zeros(size)], rcond=None)[0]
        step, mult = solution[:n], solution[n:]
        if np.linalg.norm(step) <= 1e-10 * (1 + np.linalg.norm(x)):
            lam_eq = mult[:ae.shape[0]]
            ineq = mult[ae.shape[0]:]
            if not ineq.size or ineq.min() >= -1e-9:
                lam_in = np.zeros(a.shape[0])
                lam_in[working] = ineq
                flag = iteration
                break
            del working[int(np.argmin(ineq))]
        else:
            alpha, blocking = 1.0, None
            for i in range(a.shape[0]):
                if i in working:
                    continue
                slope = a[i] @ step
                if slope > 1e-12:
                    limit = (bb[i] - a[i] @ x) / slope
                    if limit < alpha:
                        alpha, blocking = max(limit, 0.0), i
            x = x + alpha * step
            if blocking is not None:
                working.append(blocking)
    active = np.zeros(a.shape[0], dtype=bool)
    active[working] = True
    return _outputs(count, x.reshape(-1, 1), flag, active,
                    {"ineqlin": lam_in.reshape(-1, 1), "eqlin": np.asarray(lam_eq).reshape(-1, 1)})


def numeric_control_m28_groups():
    from .control_fuzzy_m28 import FUZZY_COMMANDS
    from .control_sysid_m28 import SYSID_COMMANDS

    return {
        "Control system": (allmargin, getGainCrossover, rlocus, iopzmap, dlyapchol, lqrd, lqry, lqg,
                           thiran, filt, stabsep, freqsep, hasdelay, hasInternalDelay, totaldelay,
                           absorbDelay, nmodels, isParametric, isuncertain, getPeakGain,
                           getPassiveIndex, isPassive),
        "Robust control": (hinfnorm, ncfmargin, diskmargin, makeweight),
        "Model predictive control": (mpcActiveSetSolver,),
        "System identification": SYSID_COMMANDS,
        "Fuzzy logic": FUZZY_COMMANDS,
    }


def dlyapchol(A, B):
    """Return the upper-triangular Cholesky factor R of the discrete Lyapunov solution.

    Solves A X A' - X + B B' = 0 for a stable A (X = R'R). The solution must be positive
    definite, which needs a controllable pair.

    Example: R = dlyapchol([[0.5, 0.1], [0, 0.3]], [[1], [1]])
    """
    from scipy.linalg import cholesky, solve_discrete_lyapunov

    a, b = _matrix(A, "A"), _matrix(B, "B", column=True)
    if a.shape[0] != a.shape[1] or b.shape[0] != a.shape[0]:
        raise ValueError("A must be square and B must have as many rows as A")
    if np.any(np.abs(np.linalg.eigvals(a)) >= 1):
        raise ValueError("A must have all eigenvalues inside the unit disk")
    x = solve_discrete_lyapunov(a, b @ b.conj().T)
    x = (x + x.conj().T) / 2
    try:
        return cholesky(x)
    except np.linalg.LinAlgError:
        raise ValueError("The Gramian is singular or not positive definite") from None
