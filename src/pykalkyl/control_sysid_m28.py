"""System identification from sampled input-output data (single-output, single-input).

Models are returned as dictionaries holding polynomial rows A, B, C, D, F in descending
powers of the delay operator (A(q) y = B(q)/F(q) u + C(q)/D(q) e) plus Ts, NoiseVariance,
N (samples used) and nparams. State-space estimators return sampled state-space models.
"""

import itertools

import numpy as np
from scipy.signal import lfilter

from .constrained_optimization import _count, _outputs
from .linear_systems import ss


def _vec(value, name):
    x = np.asarray(value)
    if x.dtype.kind not in "biuf" or (x.ndim > 1 and 1 not in x.shape) or x.ndim > 2 or not x.size:
        raise ValueError(f"{name} must be a nonempty numeric vector")
    x = x.astype(float).ravel()
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _pair(y, u):
    y, u = _vec(y, "y"), _vec(u, "u")
    if y.size != u.size:
        raise ValueError("y and u must have the same length")
    return y, u


def _orders(nn, count, name):
    values = np.asarray(nn)
    if values.dtype.kind not in "iuf" or values.size != count or np.any(values < 0) \
            or np.any(values != np.round(values)):
        raise ValueError(f"{name} must be a vector of {count} nonnegative integers")
    return [int(v) for v in values.ravel()]


def _row(v):
    return np.asarray(v, dtype=float).reshape(1, -1)


def _model(a, b, c, d, f, ts, variance, n, nparams, kind, **extra):
    return {"A": _row(a), "B": _row(b), "C": _row(c), "D": _row(d), "F": _row(f), "Ts": float(ts),
            "NoiseVariance": float(variance), "N": int(n), "nparams": int(nparams), "Type": kind,
            **extra}


def _regressors(y, u, na, nb, nk):
    n = y.size
    start = max(na, nb + nk - 1) if nb else na
    if n - start < na + nb + 1:
        raise ValueError("Not enough data samples for the requested orders")
    rows = np.arange(start, n)
    columns = [-y[rows - i] for i in range(1, na + 1)]
    columns += [u[rows - nk - j] for j in range(nb)]
    return start, y[rows], (np.column_stack(columns) if columns else np.zeros((rows.size, 0)))


def _arx_fit(y, u, na, nb, nk):
    start, target, phi = _regressors(y, u, na, nb, nk)
    theta = np.linalg.lstsq(phi, target, rcond=None)[0] if phi.shape[1] else np.zeros(0)
    residual = target - phi @ theta
    return theta, float(residual @ residual / residual.size), residual.size, start


def arx(y, u, orders, Ts=1):
    """Estimate an ARX model A(q) y = B(q) u + e by linear least squares.

    orders = [na nb nk]; y and u are equal-length vectors. Returns a dictionary with
    A = [1 a1 ... ana], B = [0 .. 0 b1 ... bnb] (nk leading zeros), NoiseVariance (mean squared
    residual over the samples after the first max(na, nb+nk-1)) and the sample time Ts.

    Example: m = arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1])
    """
    yv, uv = _pair(y, u)
    na, nb, nk = _orders(orders, 3, "orders")
    if nb < 1:
        raise ValueError("nb must be at least one")
    theta, loss, count, _ = _arx_fit(yv, uv, na, nb, nk)
    return _model(np.r_[1, theta[:na]], np.r_[np.zeros(nk), theta[na:]], 1, 1, 1, Ts, loss, count,
                  na + nb, "arx", nk=nk)


def ar(y, n, approach="fb", window="now", Ts=1):
    """Estimate an AR model A(q) y = e by forward-backward ('fb'), forward ('ls') or Yule-Walker ('yw').

    n is the order. Only the 'now' window (no pre- or post-windowing) is supported. Returns a
    dictionary with A = [1 a1 ... an] and NoiseVariance.

    Example: m = ar([1, 0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.6, -0.3, 0.2, 0.1, -0.1], 2)
    """
    x = _vec(y, "y")
    order = _orders(n, 1, "n")[0]
    if window != "now":
        raise ValueError("Only the 'now' window is supported")
    if approach not in ("fb", "ls", "yw"):
        raise ValueError("approach must be 'fb', 'ls' or 'yw'")
    if x.size <= 2 * order + 1 or order < 1:
        raise ValueError("Not enough data samples for the requested order")
    if approach == "yw":
        r = np.array([x[: x.size - k] @ x[k:] / x.size for k in range(order + 1)])
        toeplitz = r[np.abs(np.subtract.outer(np.arange(order), np.arange(order)))]
        theta = -np.linalg.solve(toeplitz, r[1:])
        variance = r[0] + r[1:] @ theta
        count = x.size
    else:
        rows = np.arange(order, x.size)
        phi = np.column_stack([-x[rows - i] for i in range(1, order + 1)])
        target = x[rows]
        if approach == "fb":
            back = np.column_stack([-x[rows - order + i] for i in range(1, order + 1)])
            back_target = x[rows - order]
            phi, target = np.vstack((phi, back)), np.r_[target, back_target]
        theta = np.linalg.lstsq(phi, target, rcond=None)[0]
        residual = target - phi @ theta
        variance, count = residual @ residual / residual.size, rows.size
    return _model(np.r_[1, theta], np.zeros(0), 1, 1, 1, Ts, variance, count, order, "ar")


def _poly_parts(theta, spec):
    na, nb, nc, nd, nf, nk = spec
    pos = 0
    out = []
    for size in (na, nb, nc, nd, nf):
        out.append(theta[pos:pos + size])
        pos += size
    a, b, c, d, f = out
    return np.r_[1, a], np.r_[np.zeros(nk), b], np.r_[1, c], np.r_[1, d], np.r_[1, f]


def _residual(y, u, A, B, C, D, F):
    transfer = lfilter(B, F, u)
    return lfilter(D, C, lfilter(A, [1.0], y) - transfer)


def _pem(y, u, spec, kind, Ts):
    from scipy.optimize import least_squares

    na, nb, nc, nd, nf, nk = spec
    if nb < 1:
        raise ValueError("nb must be at least one")
    if y.size < na + nb + nc + nd + nf + nk + 5:
        raise ValueError("Not enough data samples for the requested orders")
    seed = max(na, nf, 1)
    theta0, _, _, _ = _arx_fit(y, u, seed, nb, nk)
    guess = np.r_[theta0[:na], theta0[seed:seed + nb], np.zeros(nc), np.zeros(nd), theta0[:nf]]

    def fun(theta):
        e = _residual(y, u, *_poly_parts(theta, spec))
        return np.where(np.isfinite(e), e, 1e6)

    nparams = na + nb + nc + nd + nf
    fit = least_squares(fun, guess, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=500 * nparams)
    a, b, c, d, f = _poly_parts(fit.x, spec)
    residual = fun(fit.x)
    return _model(a, b, c, d, f, Ts, residual @ residual / residual.size, y.size, nparams, kind, nk=nk)


def armax(y, u, orders, Ts=1):
    """Estimate an ARMAX model A(q) y = B(q) u + C(q) e by prediction-error minimization.

    orders = [na nb nc nk]. The prediction errors use zero initial conditions and are minimized by
    Levenberg-Marquardt from an ARX starting point. Returns the model dictionary.

    Example: m = armax([0, 1, 2, 2.5, 3.1, 4, 5.2, 5.8, 7, 8.1, 8.8, 10, 11.1, 12.2, 12.9, 14], [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1], [1, 1, 1, 1])
    """
    yv, uv = _pair(y, u)
    na, nb, nc, nk = _orders(orders, 4, "orders")
    return _pem(yv, uv, (na, nb, nc, 0, 0, nk), "armax", Ts)


def oe(y, u, orders, Ts=1):
    """Estimate an output-error model y = B(q)/F(q) u + e by prediction-error minimization.

    orders = [nb nf nk]. Zero initial conditions; starts from a high-order ARX fit.

    Example: m = oe([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 1.99, 2, 2], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1])
    """
    yv, uv = _pair(y, u)
    nb, nf, nk = _orders(orders, 3, "orders")
    return _pem(yv, uv, (0, nb, 0, 0, nf, nk), "oe", Ts)


def bj(y, u, orders, Ts=1):
    """Estimate a Box-Jenkins model y = B/F u + C/D e by prediction-error minimization.

    orders = [nb nc nd nf nk]. Zero initial conditions; Levenberg-Marquardt search.

    Example: m = bj([0, 1, 1.4, 1.9, 2.1, 2.2, 2.0, 2.1, 1.9, 2.0, 2.1, 2.0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    """
    yv, uv = _pair(y, u)
    nb, nc, nd, nf, nk = _orders(orders, 5, "orders")
    return _pem(yv, uv, (0, nb, nc, nd, nf, nk), "bj", Ts)


def polyest(y, u, orders, Ts=1):
    """Estimate the general polynomial model A y = B/F u + C/D e by prediction-error minimization.

    orders = [na nb nc nd nf nk]. Zero initial conditions; Levenberg-Marquardt search.

    Example: m = polyest([0, 1, 2, 2.5, 3.1, 4, 5.2, 5.8, 7, 8.1, 8.8, 10, 11.1, 12.2], [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1])
    """
    yv, uv = _pair(y, u)
    na, nb, nc, nd, nf, nk = _orders(orders, 6, "orders")
    return _pem(yv, uv, (na, nb, nc, nd, nf, nk), "polyest", Ts)


def _iv_solve(z, phi, target):
    return np.linalg.solve(z.T @ phi, z.T @ target)


def iv4(y, u, orders, Ts=1):
    """Estimate an ARX model with the four-stage instrumental variable method.

    orders = [na nb nk]. Stages: least squares, IV with the simulated noise-free output,
    an AR noise model fitted to the residual, and a prefiltered IV refinement. Returns the
    model dictionary (consistent for colored output noise).

    Example: m = iv4([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9, 120, 250, 480, 990, 2000, 4000], [1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1], [1, 1, 1])
    """
    yv, uv = _pair(y, u)
    na, nb, nk = _orders(orders, 3, "orders")
    if nb < 1:
        raise ValueError("nb must be at least one")
    start, target, phi = _regressors(yv, uv, na, nb, nk)
    theta = np.linalg.lstsq(phi, target, rcond=None)[0]

    def parts(t):
        return np.r_[1, t[:na]], np.r_[np.zeros(nk), t[na:]]

    def stage_instruments(t):
        return np.column_stack(_full_instruments(t, yv, uv, na, nb, nk))[start:]

    theta = _iv_solve(stage_instruments(theta), phi, target)
    a, b = parts(theta)
    noise = lfilter(a, [1.0], yv) - lfilter(b, [1.0], uv)
    order = min(na + nb, noise.size // 4)
    if order >= 1:
        _, tgt, ph = _regressors(noise, noise, order, 0, 0)
        weights = np.r_[1, np.linalg.lstsq(ph, tgt, rcond=None)[0]]
        _, target_f, phi_f = _regressors(lfilter(weights, [1.0], yv), lfilter(weights, [1.0], uv), na, nb, nk)
        z_f = np.column_stack([lfilter(weights, [1.0], col)
                               for col in _full_instruments(theta, yv, uv, na, nb, nk)])[start:]
        theta = _iv_solve(z_f, phi_f, target_f)
    a, b = parts(theta)
    residual = (lfilter(a, [1.0], yv) - lfilter(b, [1.0], uv))[start:]
    return _model(a, b, 1, 1, 1, Ts, residual @ residual / residual.size, residual.size, na + nb,
                  "iv4", nk=nk)


def _full_instruments(theta, y, u, na, nb, nk):
    a, b = np.r_[1, theta[:na]], np.r_[np.zeros(nk), theta[na:]]
    x = lfilter(b, a, u)
    n = y.size

    def lag(v, k):
        return np.r_[np.zeros(k), v[:n - k]] if k else v

    return [-lag(x, i) for i in range(1, na + 1)] + [lag(u, nk + j) for j in range(nb)]


def ivar(y, na, Ts=1):
    """Estimate an AR model from noisy measurements by the instrumental variable method.

    na is the order; instruments are the outputs delayed by a further na samples, giving
    consistency for white measurement noise. Returns the model dictionary.

    Example: m = ivar([1, 0.9, 0.7, 0.8, 0.5, 0.4, 0.5, 0.3, 0.1, 0.2, 0.0, -0.1, -0.2, -0.1, -0.3, -0.2], 1)
    """
    x = _vec(y, "y")
    order = _orders(na, 1, "na")[0]
    if order < 1 or x.size < 4 * order + 2:
        raise ValueError("Not enough data samples for the requested order")
    rows = np.arange(2 * order, x.size)
    phi = np.column_stack([-x[rows - i] for i in range(1, order + 1)])
    z = np.column_stack([-x[rows - order - i] for i in range(1, order + 1)])
    theta = _iv_solve(z, phi, x[rows])
    residual = x[rows] - phi @ theta
    return _model(np.r_[1, theta], np.zeros(0), 1, 1, 1, Ts, residual @ residual / residual.size,
                  rows.size, order, "ivar")


def impulseest(y, u, n=30, nk=0):
    """Estimate n impulse-response (FIR) coefficients g(nk) ... g(nk+n-1) by least squares.

    y and u are equal-length vectors; the result is a column. No regularization is applied, so n should be moderate relative to the data length.

    Example: g = impulseest([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 3)
    """
    yv, uv = _pair(y, u)
    order, delay = _orders([n], 1, "n")[0], _orders([nk], 1, "nk")[0]
    if order < 1:
        raise ValueError("n must be at least one")
    rows = np.arange(delay + order - 1, yv.size)
    if rows.size < order:
        raise ValueError("Not enough data samples for the requested order")
    phi = np.column_stack([uv[rows - delay - j] for j in range(order)])
    return np.linalg.lstsq(phi, yv[rows], rcond=None)[0].reshape(-1, 1)


def cra(y, u, M=20, na=10, *, nargout=1):
    """Estimate the impulse response by correlation analysis with a prewhitened input.

    The input is whitened by an AR(na) filter applied to both signals. Returns ir for lags
    0..M, the cross-correlation of the whitened signals for those lags and the 99% confidence
    half-width cl = 2.58 sqrt(var(y~)/(N var(u~))).

    Example: ir = cra([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 1.99, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0], 3, 2)
    """
    count = _count(nargout, 3)
    yv, uv = _pair(y, u)
    lags, order = _orders([M], 1, "M")[0], _orders([na], 1, "na")[0]
    if yv.size <= 3 * (lags + order + 1):
        raise ValueError("Not enough data samples")
    yv, uv = yv - yv.mean(), uv - uv.mean()
    if order:
        _, tgt, ph = _regressors(uv, uv, order, 0, 0)
        whiten = np.r_[1, np.linalg.lstsq(ph, tgt, rcond=None)[0]]
    else:
        whiten = np.ones(1)
    uf, yf = lfilter(whiten, [1.0], uv), lfilter(whiten, [1.0], yv)
    n = uf.size
    cross = np.array([uf[: n - k] @ yf[k:] / n for k in range(lags + 1)])
    var_u = uf @ uf / n
    ir = cross / var_u
    cl = 2.58 * np.sqrt(yf @ yf / n / (n * var_u))
    return _outputs(count, ir.reshape(-1, 1), cross.reshape(-1, 1), float(cl))


def _frequency_vector(w, ts):
    if w is None:
        return np.arange(1, 129) * np.pi / 128 / ts
    values = _vec(w, "w")
    if np.any(values < 0):
        raise ValueError("w must be nonnegative")
    return values


def spa(y, u, M=None, w=None, Ts=1, *, nargout=1):
    """Estimate the frequency response by Blackman-Tukey spectral analysis with a Hamming lag window.

    M is the window length (default min(N/10, 30)); w are rad/s frequencies (default 128 points
    up to pi/Ts). Returns G = Phi_yu/Phi_uu (complex column), w and the noise spectrum.

    Example: G, w = spa([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1], 4, nargout=2)
    """
    count = _count(nargout, 3)
    yv, uv = _pair(y, u)
    ts = float(Ts)
    n = yv.size
    lag = min(n // 10, 30) if M is None else _orders([M], 1, "M")[0]
    if lag < 1 or lag >= n or ts <= 0:
        raise ValueError("M must satisfy 1 <= M < N and Ts must be positive")
    freq = _frequency_vector(w, ts)
    yv, uv = yv - yv.mean(), uv - uv.mean()
    taus = np.arange(-lag, lag + 1)
    window = 0.5 * (1 + np.cos(np.pi * taus / lag))

    def corr(a, b):
        return np.array([a[max(0, -t): n - max(0, t)] @ b[max(0, t): n - max(0, -t)] / n for t in taus])

    kernel = np.exp(-1j * np.outer(freq * ts, taus)) * window
    puu, pyy, pyu = kernel @ corr(uv, uv), kernel @ corr(yv, yv), kernel @ corr(uv, yv)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = pyu / puu
    phiv = np.maximum(pyy.real - np.abs(pyu) ** 2 / puu.real, 0) * ts
    return _outputs(count, g.reshape(-1, 1), freq.reshape(-1, 1), phiv.reshape(-1, 1))


def etfe(y, u, M=None, N=128, Ts=1, *, nargout=1):
    """Estimate the empirical transfer function G = Y/U from the data DFTs.

    Without M the raw ratio is returned at N frequencies k*pi/(N*Ts), k = 1..N. With M, the
    auto and cross periodograms are smoothed by a Hamming window of half-width 2*pi/M rad/sample
    before dividing. Returns G (complex column) and the rad/s frequencies.

    Example: G, w = etfe([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 2, 2, 2, 2, 2], [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0], nargout=2)
    """
    count = _count(nargout, 2)
    yv, uv = _pair(y, u)
    ts = float(Ts)
    points = _orders([N], 1, "N")[0]
    if points < 1 or ts <= 0:
        raise ValueError("N must be positive and Ts must be positive")
    freq = np.arange(1, points + 1) * np.pi / points / ts
    t = np.arange(1, yv.size + 1)
    kernel = np.exp(-1j * np.outer(freq * ts, t))
    yd, ud = kernel @ yv, kernel @ uv
    if M is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            g = yd / ud
    else:
        width = _orders([M], 1, "M")[0]
        if width < 1:
            raise ValueError("M must be at least one")
        half = 2 * np.pi / width
        distance = np.subtract.outer(freq * ts, freq * ts)
        weight = np.where(np.abs(distance) < half, 0.5 * (1 + np.cos(np.pi * distance / half)), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (weight @ (yd * np.conj(ud))) / (weight @ (np.abs(ud) ** 2))
    return _outputs(count, g.reshape(-1, 1), freq.reshape(-1, 1))


def era(h, nx, Ts=1):
    """Realize a sampled SISO state-space model from impulse-response samples (Kung's ERA).

    h = [h0 h1 h2 ...] with h0 the feedthrough; nx is the state count (at most the Hankel
    rank). Returns the sampled model ss(A, B, C, h0, Ts).

    Example: sys = era([0, 1, 1.5, 1.75, 1.875, 1.9375, 1.96875, 1.984375, 1.9921875], 1)
    """
    seq = _vec(h, "h")
    order = _orders([nx], 1, "nx")[0]
    markov = seq[1:]
    rows = markov.size // 2
    cols = markov.size - rows
    if order < 1 or rows < order or cols < order:
        raise ValueError("Not enough samples for the requested order")
    index = np.add.outer(np.arange(rows), np.arange(cols))
    hankel0, hankel1 = markov[index], markov[index + 1]
    u, s, vt = np.linalg.svd(hankel0)
    root = np.sqrt(s[:order])
    obs = u[:, :order] * root
    ctr = (root[:, None]) * vt[:order]
    a = (u[:, :order] / root).T @ hankel1 @ (vt[:order].T / root)
    return ss(a, ctr[:, :1], obs[:1], seq[0], float(Ts))


def _simulate(a, b, c, d, u, x0):
    n, m = b.shape
    x = x0.copy()
    out = np.empty((u.shape[0], c.shape[0]))
    for t in range(u.shape[0]):
        out[t] = c @ x + d @ u[t]
        x = a @ x + b @ u[t]
    return out


def n4sid(y, u, nx, s=None, Ts=1):
    """Estimate a sampled state-space model from input-output data by a subspace method (N4SID).

    y is N-by-p, u is N-by-m (vectors for SISO). A and C come from the oblique projection of
    the future outputs onto the past data along the future inputs; B, D and the initial state
    are then found by linear least squares. nx is the order; s the block-row count
    (default max(2*nx + 2, 8)). Returns the sampled model ss(A, B, C, D, Ts).

    Example: sys = n4sid(filter([0.5], [1, -0.5], idinput(100, 'prbs')), idinput(100, 'prbs'), 1)
    """
    yd = np.asarray(y, dtype=float)
    ud = np.asarray(u, dtype=float)
    yd = yd.reshape(-1, 1) if yd.ndim == 1 else yd
    ud = ud.reshape(-1, 1) if ud.ndim == 1 else ud
    if yd.ndim != 2 or ud.ndim != 2 or yd.shape[0] != ud.shape[0] or not (
            np.isfinite(yd).all() and np.isfinite(ud).all()):
        raise ValueError("y and u must be finite arrays with the same number of rows")
    order = _orders([nx], 1, "nx")[0]
    n, p = yd.shape
    m = ud.shape[1]
    blocks = max(2 * order + 2, 8) if s is None else _orders([s], 1, "s")[0]
    cols = n - 2 * blocks + 1
    if order < 1 or blocks <= order or cols < 4 * blocks:
        raise ValueError("Not enough data samples for the requested order")

    def hankel(data, first):
        return np.vstack([data[first + i: first + i + cols].T for i in range(blocks)])

    up, uf = hankel(ud, 0), hankel(ud, blocks)
    yp, yf = hankel(yd, 0), hankel(yd, blocks)
    wp = np.vstack((up, yp))
    projector = np.eye(cols) - uf.T @ np.linalg.pinv(uf @ uf.T) @ uf
    oblique = (yf @ projector) @ np.linalg.pinv(wp @ projector) @ wp
    u_svd, sv, _ = np.linalg.svd(oblique, full_matrices=False)
    gamma = u_svd[:, :order] * np.sqrt(sv[:order])
    a = np.linalg.lstsq(gamma[:-p], gamma[p:], rcond=None)[0]
    c = gamma[:p]
    # B, D and x0 enter the response linearly.
    columns = []
    zero_u = np.zeros_like(ud)
    for k in range(order):
        e = np.zeros(order)
        e[k] = 1
        columns.append(_simulate(a, np.zeros((order, m)), c, np.zeros((p, m)), zero_u, e).ravel())
    for i in range(order):
        for j in range(m):
            b = np.zeros((order, m))
            b[i, j] = 1
            columns.append(_simulate(a, b, c, np.zeros((p, m)), ud, np.zeros(order)).ravel())
    for i in range(p):
        for j in range(m):
            d = np.zeros((p, m))
            d[i, j] = 1
            columns.append(_simulate(a, np.zeros((order, m)), c, d, ud, np.zeros(order)).ravel())
    solution = np.linalg.lstsq(np.column_stack(columns), yd.ravel(), rcond=None)[0]
    b = solution[order:order + order * m].reshape(order, m)
    d = solution[order + order * m:].reshape(p, m)
    return ss(a, b, c, d, float(Ts))


def goodnessOfFit(x, xref, cost):
    """Measure how well a simulated or predicted signal x matches a reference xref.

    cost 'NRMSE' gives 1 - ||xref - x||/||xref - mean(xref)||, 'NMSE' gives
    1 - ||xref - x||^2/||xref - mean(xref)||^2 and 'MSE' gives ||xref - x||^2/N, per column.

    Example: fit = goodnessOfFit([1.1, 1.9, 3.2, 3.9], [1, 2, 3, 4], 'NRMSE')
    """
    a = np.asarray(x, dtype=float)
    b = np.asarray(xref, dtype=float)
    a, b = (v.reshape(-1, 1) if v.ndim == 1 else v for v in (a, b))
    if a.shape != b.shape or a.ndim != 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("x and xref must be finite and have the same size")
    if cost not in ("NRMSE", "NMSE", "MSE"):
        raise ValueError("cost must be 'NRMSE', 'NMSE' or 'MSE'")
    err = ((b - a) ** 2).sum(axis=0)
    if cost == "MSE":
        result = err / a.shape[0]
    else:
        scale = ((b - b.mean(axis=0)) ** 2).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1 - (np.sqrt(err / scale) if cost == "NRMSE" else err / scale)
    return float(result[0]) if result.size == 1 else result.reshape(1, -1)


def _check_model(model):
    if not isinstance(model, dict) or not {"A", "NoiseVariance", "N", "nparams"} <= model.keys():
        raise TypeError("Supply a model dictionary returned by arx, ar, armax, oe, bj, polyest, iv4 or ivar")
    return model


def aic(model):
    """Compute Akaike's information criterion N*log(var) + 2*np + N*(log(2*pi) + 1) for a model.

    The model is a dictionary from arx, ar, armax, oe, bj, polyest, iv4 or ivar; N is the number
    of samples used in the estimation.

    Example: value = aic(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    m = _check_model(model)
    return float(m["N"] * np.log(m["NoiseVariance"]) + 2 * m["nparams"] + m["N"] * (np.log(2 * np.pi) + 1))


def fpe(model):
    """Compute Akaike's final prediction error var*(1 + np/N)/(1 - np/N) for a model.

    Example: value = fpe(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    m = _check_model(model)
    ratio = m["nparams"] / m["N"]
    if ratio >= 1:
        raise ValueError("Too few samples for the number of parameters")
    return float(m["NoiseVariance"] * (1 + ratio) / (1 - ratio))


def nparams(model):
    """Return the number of estimated parameters of a model dictionary.

    Example: n = nparams(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    return _check_model(model)["nparams"]


def _flat(model, key):
    return np.asarray(model[key], dtype=float).ravel() if key in model else np.ones(1)


def resid(y, u, model):
    """Return the one-step prediction errors of a model dictionary on data (y, u) as a column.

    e = (D/C) (A y - (B/F) u) with zero initial conditions; ar-type models ignore u.

    Example: e = resid([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    m = _check_model(model)
    yv = _vec(y, "y")
    b = _flat(m, "B")
    if b.size and m["Type"] != "ar" and np.any(b):
        uv = _vec(u, "u")
        if uv.size != yv.size:
            raise ValueError("y and u must have the same length")
        transfer = lfilter(b, _flat(m, "F"), uv)
    else:
        transfer = 0.0
    return lfilter(_flat(m, "D"), _flat(m, "C"), lfilter(_flat(m, "A"), [1.0], yv) - transfer).reshape(-1, 1)


def pe(y, u, model, k=1):
    """Return model prediction errors: k = 1 for one-step errors, k = Inf for simulation errors.

    The simulation error is y - (B/(A F)) u with zero initial conditions.

    Example: e = pe([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]), 1)
    """
    if np.ndim(k) != 0 or not (k == 1 or k == np.inf):
        raise ValueError("Only k = 1 and k = Inf are supported")
    if k == 1:
        return resid(y, u, model)
    m = _check_model(model)
    if m["Type"] in ("ar", "ivar"):
        raise ValueError("Simulation error needs an input-output model")
    yv, uv = _pair(y, u)
    simulated = lfilter(_flat(m, "B"), np.convolve(_flat(m, "A"), _flat(m, "F")), uv)
    return (yv - simulated).reshape(-1, 1)


_TAPS = {2: (2, 1), 3: (3, 2), 4: (4, 3), 5: (5, 3), 6: (6, 5), 7: (7, 6), 8: (8, 6, 5, 4), 9: (9, 5),
         10: (10, 7), 11: (11, 9), 12: (12, 11, 10, 4), 13: (13, 12, 11, 8), 14: (14, 13, 12, 2),
         15: (15, 14), 16: (16, 15, 13, 4)}


def _prbs(n, length):
    state = [1] * n
    taps = _TAPS[n]
    out = np.empty(length, dtype=int)
    for i in range(length):
        out[i] = state[-1]
        feedback = 0
        for tap in taps:
            feedback ^= state[tap - 1]
        state = [feedback] + state[:-1]
    return out


def idinput(N, type="rbs", band=None, levels=None, *, seed=None):
    """Generate an identification input: 'rgs' (Gaussian), 'rbs' (random binary) or 'prbs'.

    N is the length or [Period 1 NumPeriods]. band = [0 B] sets the low-pass edge as a fraction
    of the Nyquist frequency (for 'prbs' the clock period is round(1/B) samples). levels
    = [low high] (default [-1 1]); 'rgs' uses mean (low+high)/2 and standard deviation
    (high-low)/6. 'prbs' needs a period 2^n-1 (n = 2..16) and is deterministic; the keyword
    seed fixes the random types. Returns a column.

    Example: u = idinput(15, 'prbs')
    """
    from scipy.signal import butter, lfilter as _lfilter

    if type not in ("rgs", "rbs", "prbs"):
        raise ValueError("type must be 'rgs', 'rbs' or 'prbs'")
    low, high = (-1.0, 1.0) if levels is None else tuple(np.asarray(levels, dtype=float).ravel())
    edges = np.array([0.0, 1.0]) if band is None else np.asarray(band, dtype=float).ravel()
    if edges.size != 2 or not 0 <= edges[0] < edges[1] <= 1 or high <= low:
        raise ValueError("band must be [0 B] with B in (0, 1] and levels must be [low high]")
    if edges[0] != 0:
        raise ValueError("Only low-pass bands [0 B] are supported")
    spec = np.asarray(N)
    if spec.size == 3:
        period, channels, repeats = (int(v) for v in spec.ravel())
        if channels != 1:
            raise ValueError("Only one input channel is supported")
        length = period * repeats
    elif spec.size == 1:
        period, length = None, int(spec)
    else:
        raise ValueError("N must be a length or [Period NU NumPeriod]")
    if length < 1:
        raise ValueError("The signal length must be positive")
    if type == "prbs":
        clock = max(1, int(round(1 / edges[1])))
        if period is None:
            bits = max(2, int(np.ceil(np.log2(-(-length // clock) + 1))))
        else:
            if period % clock:
                raise ValueError("Period must be a multiple of the clock period")
            chips = period // clock
            bits = int(np.log2(chips + 1))
            if 2 ** bits - 1 != chips:
                raise ValueError("Period must equal (2^n - 1) times the clock period")
        if bits not in _TAPS:
            raise ValueError("The PRBS order must be between 2 and 16")
        base = _prbs(bits, 2 ** bits - 1)
        chips_needed = -(-length // clock)
        sequence = np.tile(base, -(-chips_needed // base.size))
        bits_out = np.repeat(sequence, clock)[:length]
        return np.where(bits_out == 1, high, low).astype(float).reshape(-1, 1)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(length)
    if edges[1] < 1:
        b, a = butter(6, edges[1])
        noise = _lfilter(b, a, noise)
    if type == "rbs":
        return np.where(noise >= 0, high, low).astype(float).reshape(-1, 1)
    noise = (noise - noise.mean()) / noise.std()
    return ((high + low) / 2 + (high - low) / 6 * noise).reshape(-1, 1)


def pexcit(u, maxorder=None):
    """Return the maximal order of persistent excitation of an input signal.

    The largest n for which the n-by-n sample covariance matrix of the lagged input
    [u(t-1) ... u(t-n)] is nonsingular (relative eigenvalue tolerance 1e-8), searched up to
    maxorder (default min(N/4, 100)). The mean is not removed.

    Example: n = pexcit([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
    """
    x = _vec(u, "u")
    limit = min(x.size // 4, 100) if maxorder is None else _orders([maxorder], 1, "maxorder")[0]
    best = 0
    for n in range(1, max(limit, 0) + 1):
        rows = np.arange(n, x.size)
        phi = np.column_stack([x[rows - i] for i in range(1, n + 1)])
        eig = np.linalg.eigvalsh(phi.T @ phi / rows.size)
        if eig[-1] <= 0 or eig[0] < 1e-8 * eig[-1]:
            break
        best = n
    return best


def nkshift(u, nk):
    """Shift a signal by nk samples: delay for positive nk, advance for negative, zero filled.

    Example: v = nkshift([1, 2, 3, 4], 1)
    """
    x = np.asarray(u, dtype=float)
    if x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("u must be a finite vector or matrix")
    shift = int(np.asarray(nk).item()) if np.size(nk) == 1 else None
    if shift is None or shift != np.asarray(nk).item():
        raise ValueError("nk must be an integer")
    out = np.zeros_like(x)
    n = x.shape[0]
    if abs(shift) < n:
        if shift >= 0:
            out[shift:] = x[: n - shift]
        else:
            out[:n + shift] = x[-shift:]
    return out


def delayest(y, u, na=2, nb=2, nkmax=20, *, nargout=1):
    """Estimate the input delay in samples by comparing ARX fits over candidate delays.

    For nk = 0..nkmax fit an ARX model with orders [na nb nk] on a common sample range and
    return the nk with the smallest loss, and optionally the loss vector.

    Example: nk = delayest([0, 0, 0, 1, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 2, 3, 1, 0, 1], [1, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 2, 3, 1, 0, 1, 1, 2, 0], 1, 1, 5)
    """
    count = _count(nargout, 2)
    yv, uv = _pair(y, u)
    a, b, kmax = (_orders([v], 1, name)[0] for v, name in ((na, "na"), (nb, "nb"), (nkmax, "nkmax")))
    if b < 1:
        raise ValueError("nb must be at least one")
    start = max(a, b + kmax - 1)
    if yv.size - start < a + b + 2:
        raise ValueError("Not enough data samples for nkmax")
    losses = []
    for nk in range(kmax + 1):
        rows = np.arange(start, yv.size)
        cols = [-yv[rows - i] for i in range(1, a + 1)] + [uv[rows - nk - j] for j in range(b)]
        phi = np.column_stack(cols)
        theta = np.linalg.lstsq(phi, yv[rows], rcond=None)[0]
        residual = yv[rows] - phi @ theta
        losses.append(float(residual @ residual / rows.size))
    return _outputs(count, int(np.argmin(losses)), np.asarray(losses).reshape(-1, 1))


def struc(na, nb, nk):
    """Generate all combinations of ARX orders as rows [na nb nk], nk varying fastest.

    Example: NN = struc([1, 2], [1, 2], [0, 1])
    """
    ranges = [np.asarray(v).ravel() for v in (na, nb, nk)]
    if any(r.dtype.kind not in "iuf" or not r.size or np.any(r < 0) or np.any(r != np.round(r))
           for r in ranges):
        raise ValueError("na, nb and nk must be vectors of nonnegative integers")
    return np.asarray(list(itertools.product(*[r.astype(int) for r in ranges])), dtype=float)


def arxstruc(ye, ue, yv, uv, NN):
    """Compute validation losses for ARX structures estimated on one data set.

    Each row of NN is [na nb nk]. The model is fitted on (ye, ue); the result has one row
    [loss na nb nk] per structure, where loss is the mean squared one-step error on (yv, uv).

    Example: V = arxstruc([0, 1, 2, 2.5, 3, 3.5, 4, 4.2, 4.5, 4.6, 4.7, 4.8], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 2, 2.4, 3, 3.6, 4, 4.1, 4.4, 4.6, 4.8, 4.8], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [[1, 1, 1], [2, 1, 1]])
    """
    y1, u1 = _pair(ye, ue)
    y2, u2 = _pair(yv, uv)
    structures = np.atleast_2d(np.asarray(NN, dtype=float))
    if structures.ndim != 2 or structures.shape[1] != 3:
        raise ValueError("NN must have three columns [na nb nk]")
    rows = []
    for na, nb, nk in structures:
        na, nb, nk = _orders([na, nb, nk], 3, "NN")
        theta = _arx_fit(y1, u1, na, nb, nk)[0]
        start, target, phi = _regressors(y2, u2, na, nb, nk)
        residual = target - phi @ theta
        rows.append([float(residual @ residual / residual.size), na, nb, nk])
    return np.asarray(rows)


SYSID_COMMANDS = (arx, ar, armax, oe, bj, polyest, iv4, ivar, impulseest, cra, spa, etfe, era, n4sid,
                  goodnessOfFit, aic, fpe, nparams, resid, pe, idinput, pexcit, nkshift, delayest,
                  struc, arxstruc)
