"""Parametric estimators for the M32 system-identification commands (state-space, transfer function, process, recursive)."""

import numpy as np

from .constrained_optimization import _count, _outputs
from .control import tf
from .control_sysid_m28 import _orders, _pair, n4sid
from .linear_systems import ss
from .optimization import _positive_scalar


def _simulate_ss(a, b, c, d, u, x0):
    out = np.empty(u.shape[0])
    x = x0.copy()
    for t in range(u.shape[0]):
        out[t] = float(np.squeeze(c @ x + d @ u[t]))
        x = a @ x + b @ u[t]
    return out


def ssest(y, u, nx, Ts=1):
    """Estimate a sampled single-output state-space model: subspace start, then output-error refinement.

    y and u are vectors (single input, single output) and nx the model order (1 to 6). The
    n4sid estimate is refined by nonlinear least squares on the simulation error with a free
    initial state; the matrices A, B, C and D are all free, so only input-output behavior is
    identifiable. Returns ss(A, B, C, D, Ts).

    Example: sys = ssest(filter([0.5], [1, -0.5], idinput(200, 'prbs')), idinput(200, 'prbs'), 1)
    """
    from scipy.optimize import least_squares

    yv, uv = _pair(y, u)
    order = _orders([nx], 1, "nx")[0]
    if not 1 <= order <= 6:
        raise ValueError("nx must be between 1 and 6")
    init = n4sid(yv, uv, order, Ts=Ts)
    ud = uv.reshape(-1, 1)
    n = order

    def unpack(p):
        return (p[:n * n].reshape(n, n), p[n * n:n * n + n].reshape(n, 1),
                p[n * n + n:n * n + 2 * n].reshape(1, n), p[n * n + 2 * n:n * n + 2 * n + 1].reshape(1, 1),
                p[n * n + 2 * n + 1:])

    def residual(p):
        a, b, c, d, x0 = unpack(p)
        return _simulate_ss(a, b, c, d, ud, x0) - yv

    def best_x0(a, b, c, d):
        base = _simulate_ss(a, b, c, d, ud, np.zeros(n))
        cols = []
        for k in range(n):
            e = np.zeros(n)
            e[k] = 1.0
            cols.append(_simulate_ss(a, np.zeros((n, 1)), c, np.zeros((1, 1)), np.zeros_like(ud), e))
        return np.linalg.lstsq(np.column_stack(cols), yv - base, rcond=None)[0]

    p0 = np.r_[init.A.ravel(), init.B.ravel(), init.C.ravel(), init.D.ravel(),
               best_x0(init.A, init.B, init.C, init.D)]
    result = least_squares(residual, p0, method="lm", max_nfev=400 * p0.size)
    best = result.x if np.sum(result.fun ** 2) <= np.sum(residual(p0) ** 2) else p0
    a, b, c, d, _ = unpack(best)
    return ss(a, b, c, d, float(Ts))


def _zoh_response(num, den, u, t):
    from scipy.signal import lsim

    return lsim((num, den), U=u, T=t, interp=False)[1]


def tfest(y, u, np_, nz, Ts=1):
    """Estimate a continuous transfer function with np_ poles and nz zeros from sampled data.

    The input is treated as piecewise constant (zero-order hold) and the system as starting from
    rest. A state-variable-filter regression gives the starting point and nonlinear least squares
    on the simulation error refines the coefficients. Returns a tf model; np_ >= nz is required.

    Example: sys = tfest(filter([0.1], [1, -0.9], idinput(200, 'rbs')), idinput(200, 'rbs'), 1, 0, 1)
    """
    from scipy.optimize import least_squares

    yv, uv = _pair(y, u)
    poles, zeros = _orders([np_], 1, "np")[0], _orders([nz], 1, "nz")[0]
    dt = _positive_scalar(Ts, "Ts")
    if poles < 1 or zeros > poles or yv.size < 4 * (poles + zeros + 2):
        raise ValueError("Need np >= 1, nz <= np and enough samples")
    t = dt * np.arange(yv.size)
    from scipy.signal import lsim, tf2ss

    def build(p):
        return p[poles:], np.r_[1.0, p[:poles]]

    def residual(p):
        num, den = build(p)
        if np.any(np.roots(den).real >= 0):
            return np.full(yv.size, 1e3 * (1 + np.abs(yv).max()))
        return _zoh_response(num, den, uv, t) - yv

    def start_point(lam):
        # state-variable filter 1/(s+lam)^np; states are s^k times the filtered signal
        den_f = np.poly(-lam * np.ones(poles))
        sys_f = tf2ss([1.0], den_f)

        def derivs(sig):
            states = lsim(sys_f, U=sig, T=t, interp=False)[2]
            return np.asarray(states).reshape(len(t), -1)[:, ::-1]

        yd, ud = derivs(yv), derivs(uv)
        top = yv - yd @ den_f[::-1][:poles]
        cols = [-yd[:, k] for k in range(poles)] + [ud[:, k] for k in range(zeros + 1)]
        theta = np.linalg.lstsq(np.column_stack(cols), top, rcond=None)[0]
        den0 = np.r_[1.0, theta[:poles][::-1]]
        roots = np.roots(den0)
        roots = np.where(roots.real >= 0, -np.abs(roots.real) - 1e-3 + 1j * roots.imag, roots)
        den0 = np.real(np.poly(roots))
        return np.r_[den0[1:], theta[poles:][::-1]]

    best, best_cost = None, np.inf
    for lam in (2.0 / (dt * poles), 0.5 / (dt * poles), 0.1 / (dt * poles), 10.0 / (t[-1] + dt)):
        try:
            x0 = start_point(min(lam, 5.0 / dt))
            result = least_squares(residual, x0, method="lm", max_nfev=2000)
        except (ValueError, np.linalg.LinAlgError):
            continue
        cost = float(np.sum(result.fun ** 2))
        if np.isfinite(cost) and cost < best_cost:
            best, best_cost = result.x, cost
        if best_cost < 1e-18 * (1 + float(yv @ yv)):
            break
    if best is None:
        raise ValueError("The transfer function fit did not converge")
    num, den = build(best)
    return tf(num, den)


_PROCESS_TYPES = {"P0": (False, False, False), "P1": (True, False, False), "P1D": (True, False, True),
                  "P2": (True, True, False), "P2D": (True, True, True), "P1I": (True, False, False)}


def procest(y, u, type="P1D", Ts=1):
    """Fit a continuous process model to sampled data by nonlinear least squares on the simulation error.

    type is P0 (gain), P1 (gain, one time constant), P1D (with dead time), P2, P2D (two real
    time constants) or P1I (integrator with one lag). Dead time is applied by linear
    interpolation of the input; the system starts at rest. Returns a dictionary with Kp, Tp1,
    Tp2, Td, Type, Ts, NoiseVariance and N.

    Example: m = procest([0, 0.4, 0.7, 0.9, 1.0, 1.1, 1.1, 1.2], [1, 1, 1, 1, 1, 1, 1, 1], 'P1')
    """
    from scipy.optimize import least_squares
    from scipy.signal import lsim

    kind = str(type).upper()
    if kind not in _PROCESS_TYPES:
        raise ValueError("type must be one of " + ", ".join(_PROCESS_TYPES))
    yv, uv = _pair(y, u)
    dt = _positive_scalar(Ts, "Ts")
    t = dt * np.arange(yv.size)
    lag1, lag2, delay = _PROCESS_TYPES[kind]
    integrator = kind == "P1I"
    horizon = t[-1] if t[-1] > 0 else 1.0

    def nonlinear_parts(p):
        idx = 0
        t1 = np.exp(p[idx]) if lag1 else None
        idx += 1 if lag1 else 0
        t2 = np.exp(p[idx]) if lag2 else None
        idx += 1 if lag2 else 0
        td = np.exp(p[idx]) if delay else 0.0
        return t1, t2, td

    def unit_response(p):
        t1, t2, td = nonlinear_parts(p)
        delayed = np.interp(t - td, t, uv, left=0.0) if td else uv
        if kind == "P0":
            return delayed
        if t2:
            den = np.polymul([t1, 1.0], [t2, 1.0])
        else:
            den = np.array([t1, 1.0, 0.0]) if integrator else np.array([t1, 1.0])
        return lsim(([1.0], den), U=delayed, T=t, interp=True)[1]

    def projected(p):
        s = unit_response(p)
        k = float(s @ yv / max(s @ s, 1e-300))
        return k * s - yv

    count = int(lag1) + int(lag2) + int(delay)
    if count == 0:
        s = unit_response(np.zeros(0))
        gain = float(s @ yv / max(s @ s, 1e-300))
        return {"Type": kind, "Kp": gain, "Tp1": 0.0, "Tp2": 0.0, "Td": 0.0, "Ts": dt,
                "NoiseVariance": float(np.mean((gain * s - yv) ** 2)), "N": int(yv.size)}
    best, best_cost = None, np.inf
    delays = np.geomspace(dt, 0.2 * horizon, 6) if delay else (0.0,)
    for scale in (0.3, 0.05):
        for first_delay in delays:
            start = []
            if lag1:
                start.append(np.log(horizon * scale))
            if lag2:
                start.append(np.log(horizon * scale * 0.3))
            if delay:
                start.append(np.log(first_delay))
            try:
                res = least_squares(projected, np.array(start), method="lm", max_nfev=600,
                                    ftol=1e-14, xtol=1e-14, gtol=1e-14)
            except (ValueError, np.linalg.LinAlgError):
                continue
            cost = float(np.sum(res.fun ** 2))
            if np.isfinite(cost) and cost < best_cost:
                best, best_cost = res.x, cost
    if best is None:
        raise ValueError("The process model fit did not converge")
    from scipy.optimize import minimize

    polish = minimize(lambda p: float(np.sum(projected(p) ** 2)), best, method="Nelder-Mead",
                      options={"xatol": 1e-10, "fatol": 1e-24, "maxiter": 2000, "maxfev": 4000})
    if polish.fun < best_cost:
        best, best_cost = polish.x, float(polish.fun)
    t1, t2, td = nonlinear_parts(best)
    s = unit_response(best)
    k = float(s @ yv / max(s @ s, 1e-300))
    return {"Type": kind, "Kp": k, "Tp1": float(t1) if t1 else 0.0, "Tp2": float(t2) if t2 else 0.0,
            "Td": float(td), "Ts": dt, "NoiseVariance": best_cost / yv.size, "N": int(yv.size)}


def _recursive(y, u, nn, lam, init, filtered):
    yv, uv = _pair(y, u)
    na, nb, nc, nk = _orders(nn, 4, "nn")
    forget = float(lam)
    if not 0 < forget <= 1:
        raise ValueError("The forgetting factor must lie in (0, 1]")
    if nb < 1:
        raise ValueError("nb must be at least one")
    npar = na + nb + nc
    theta = np.zeros(npar) if init is None else np.asarray(init, dtype=float).ravel()
    if theta.size != npar:
        raise ValueError("The initial parameter vector must have na+nb+nc entries")
    cov = 1e4 * np.eye(npar)
    eps = np.zeros(yv.size)
    history = np.zeros((yv.size, npar))
    pred = np.zeros(yv.size)
    psi_hist = np.zeros((yv.size, npar))
    for t in range(yv.size):
        phi = np.zeros(npar)
        for i in range(na):
            phi[i] = -yv[t - 1 - i] if t - 1 - i >= 0 else 0.0
        for j in range(nb):
            phi[na + j] = uv[t - nk - j] if t - nk - j >= 0 else 0.0
        for k in range(nc):
            phi[na + nb + k] = eps[t - 1 - k] if t - 1 - k >= 0 else 0.0
        pred[t] = phi @ theta
        eps[t] = yv[t] - pred[t]
        psi = phi
        if filtered and nc:
            c = theta[na + nb:]
            psi = phi.copy()
            for k in range(nc):
                if t - 1 - k >= 0:
                    psi = psi - c[k] * psi_hist[t - 1 - k]
        psi_hist[t] = psi
        gain = cov @ psi / (forget + psi @ cov @ psi)
        theta = theta + gain * eps[t]
        cov = (cov - np.outer(gain, psi @ cov)) / forget
        history[t] = theta
    return history, pred.reshape(-1, 1)


def rplr(y, u, nn, lam=1.0, theta0=None, *, nargout=2):
    """Recursive pseudo-linear regression (extended least squares) for ARMAX models with forgetting.

    nn = [na nb nc nk]; lam is the forgetting factor. Returns the parameter history
    (one row per sample; columns a1..ana, b1..bnb, c1..cnc) and the one-step predictions.

    Example: th, yh = rplr([0, 1, 0.5, 1.2, 0.9, 1.1, 1.0, 1.0], [1, 0, 1, 1, 0, 1, 1, 1], [1, 1, 0, 1], 0.99, nargout=2)
    """
    count = _count(nargout, 2)
    hist, pred = _recursive(y, u, nn, lam, theta0, False)
    return _outputs(count, hist, pred)


def rpem(y, u, nn, lam=1.0, theta0=None, *, nargout=2):
    """Recursive prediction-error method for ARMAX models: gradient filtered by 1/C(q), with forgetting.

    nn = [na nb nc nk]; with nc = 0 it coincides with recursive least squares. Returns the
    parameter history and the one-step predictions as in rplr.

    Example: th, yh = rpem([0, 1, 0.5, 1.2, 0.9, 1.1, 1.0, 1.0], [1, 0, 1, 1, 0, 1, 1, 1], [1, 1, 0, 1], 0.99, nargout=2)
    """
    count = _count(nargout, 2)
    hist, pred = _recursive(y, u, nn, lam, theta0, True)
    return _outputs(count, hist, pred)


EST_COMMANDS = (ssest, tfest, procest, rplr, rpem)
