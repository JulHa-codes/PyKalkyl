"""System-identification data utilities for the M32 commands (trends, filtering, gaps, frequency data, diagnostics)."""

from fractions import Fraction

import numpy as np
from scipy.signal import lfilter

from .constrained_optimization import _count, _outputs
from .control_models_m32 import _frd_dict
from .control_sysid_m28 import _model, _orders, _pair, _regressors, _vec, delayest, pe, pexcit
from .linear_systems import StateSpace
from .optimization import _finite_scalar, _positive_scalar


def _columns(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "biuf" or a.ndim not in (1, 2) or not a.size:
        raise ValueError(f"{name} must be a nonempty numeric vector or matrix")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a.reshape(-1, 1) if a.ndim == 1 else a


def iddata(y, u=None, Ts=1):
    """Bundle output and input samples (equal row counts) with a sample time into a dictionary.

    Keys: OutputData, InputData (empty when u is omitted), Ts and N. Signals become columns.

    Example: d = iddata([1, 2, 3, 4], [1, 0, 1, 0], 0.5)
    """
    yv = _columns(y, "y")
    uv = np.zeros((yv.shape[0], 0)) if u is None or np.size(u) == 0 else _columns(u, "u")
    if uv.shape[0] != yv.shape[0]:
        raise ValueError("y and u must have the same number of samples")
    return {"OutputData": yv, "InputData": uv, "Ts": _positive_scalar(Ts, "Ts"), "N": yv.shape[0]}


def idpoly(A=1, B=0, C=1, D=1, F=1, NoiseVariance=1, Ts=1):
    """Build a polynomial model dictionary A(q)y = B(q)/F(q) u + C(q)/D(q) e (descending powers of q).

    Compatible with resid, pe and the other polynomial-model commands. A, C, D and F are
    normalized to have a leading one; B may carry leading zeros for input delay.

    Example: m = idpoly([1, -0.5], [0, 1])
    """
    rows = []
    for name, v in (("A", A), ("B", B), ("C", C), ("D", D), ("F", F)):
        r = _vec(v, name)
        if name != "B":
            if r[0] == 0:
                raise ValueError(f"{name} must have a nonzero leading coefficient")
            r = r / r[0]
        rows.append(r)
    a, b, c, d, f = rows
    count = (a.size - 1) + (c.size - 1) + (d.size - 1) + (f.size - 1) + np.trim_zeros(b, "f").size
    return _model(a, b, c, d, f, _positive_scalar(Ts, "Ts"), _finite_scalar(NoiseVariance, "NoiseVariance"),
                  0, count, "idpoly")


def polydata(model):
    """Return the polynomial rows (A, B, C, D, F) of a polynomial model dictionary.

    Example: A, B, C, D, F = polydata(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    if not isinstance(model, dict) or not {"A", "B", "C", "D", "F"} <= model.keys():
        raise TypeError("Supply a polynomial model dictionary such as the result of arx or idpoly")
    return tuple(np.asarray(model[k], dtype=float).reshape(1, -1).copy() for k in "ABCDF")


def idss(A, B, C, D, K=None, Ts=0):
    """Create a state-space model; the optional noise gain K is validated and then dropped.

    Example: sys = idss([[0.5]], [[1]], [[1]], [[0]], [[0.2]], 1)
    """
    from .linear_systems import ss

    model = ss(A, B, C, D, Ts)
    if K is not None:
        k = np.asarray(K, dtype=float)
        k = k.reshape(-1, 1) if k.ndim < 2 else k
        if k.shape != (model.A.shape[0], model.C.shape[0]):
            raise ValueError("K must have one row per state and one column per output")
    return model


def idssdata(sys):
    """Return A, B, C, D, K and x0 of a state-space model; K and x0 are zeros because they are not stored.

    Example: A, B, C, D, K, x0 = idssdata(idss([[0.5]], [[1]], [[1]], [[0]], None, 1))
    """
    if not isinstance(sys, StateSpace):
        raise TypeError("Supply a state-space model")
    n = sys.A.shape[0]
    return (sys.A.copy(), sys.B.copy(), sys.C.copy(), sys.D.copy(),
            np.zeros((n, sys.C.shape[0])), np.zeros((n, 1)))


def getTrend(x, degree=1):
    """Fit a polynomial trend of the given degree (0 or 1 or more) per column versus the sample index.

    Returns a dictionary with Degree, Coefficients (descending powers, one column per signal)
    and Length; retrend adds such a trend back to data.

    Example: tr = getTrend([1, 3, 5.1, 7, 8.9], 1)
    """
    data = _columns(x, "x")
    deg = int(degree)
    if deg != degree or deg < 0 or deg >= data.shape[0]:
        raise ValueError("degree must be a nonnegative integer smaller than the number of samples")
    idx = np.arange(data.shape[0], dtype=float)
    coef = np.column_stack([np.polyfit(idx, data[:, j], deg) for j in range(data.shape[1])])
    return {"Degree": deg, "Coefficients": coef, "Length": data.shape[0]}


def retrend(x, trend):
    """Add a trend from getTrend back onto data (the first sample of x sits at sample index 0).

    Example: y = retrend([0, 0, 0, 0, 0], getTrend([1, 3, 5.1, 7, 8.9], 1))
    """
    if not isinstance(trend, dict) or not {"Degree", "Coefficients"} <= trend.keys():
        raise TypeError("Supply a trend dictionary created by getTrend")
    data = _columns(x, "x")
    coef = np.asarray(trend["Coefficients"], dtype=float)
    if coef.shape[1] != data.shape[1]:
        raise ValueError("The trend must have one column per signal")
    idx = np.arange(data.shape[0], dtype=float)
    out = data + np.column_stack([np.polyval(coef[:, j], idx) for j in range(data.shape[1])])
    return out[:, 0] if np.ndim(x) == 1 else out


def idfilt(x, ord, Wn, type="low", Ts=1):
    """Apply a zero-phase Butterworth filter of order ord to the columns of x.

    Wn is the cutoff in rad per time unit (a pair for 'bandpass'/'stop'), type is 'low',
    'high', 'bandpass' or 'stop', and Ts the sample time. Cutoffs must be below the
    Nyquist frequency pi/Ts. The data are filtered forward and backward (squared magnitude).

    Example: y = idfilt([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], 2, 1.0, 'low')
    """
    from scipy.signal import butter, sosfiltfilt

    data = _columns(x, "x")
    order = int(ord)
    dt = _positive_scalar(Ts, "Ts")
    kinds = {"low": "lowpass", "high": "highpass", "bandpass": "bandpass", "stop": "bandstop"}
    if order != ord or order < 1 or type not in kinds:
        raise ValueError("ord must be a positive integer and type one of low, high, bandpass, stop")
    edges = np.asarray(Wn, dtype=float).ravel() * dt / np.pi
    need = 2 if type in ("bandpass", "stop") else 1
    if edges.size != need or np.any(edges <= 0) or np.any(edges >= 1) or (need == 2 and edges[0] >= edges[1]):
        raise ValueError("Wn must lie strictly between 0 and pi/Ts (increasing for band filters)")
    sos = butter(order, edges if need == 2 else edges[0], btype=kinds[type], output="sos")
    if data.shape[0] <= 3 * (2 * sos.shape[0] + 1):
        raise ValueError("Not enough samples for the filter order")
    out = np.column_stack([sosfiltfilt(sos, data[:, j]) for j in range(data.shape[1])])
    return out[:, 0] if np.ndim(x) == 1 else out


def idresamp(x, R, Ts=1):
    """Resample data by the rational factor R using a polyphase anti-aliasing FIR.

    R > 1 gives R times as many samples, R < 1 decimates; R is approximated by a ratio of
    integers with denominator up to 100. Returns the new data and the new sample time Ts/R.

    Example: y, ts = idresamp([1, 2, 3, 4, 5, 6, 7, 8], 2, 0.5)
    """
    from scipy.signal import resample_poly

    data = _columns(x, "x")
    ratio = Fraction(_positive_scalar(R, "R")).limit_denominator(100)
    out = np.column_stack([resample_poly(data[:, j], ratio.numerator, ratio.denominator)
                           for j in range(data.shape[1])])
    return (out[:, 0] if np.ndim(x) == 1 else out), _positive_scalar(Ts, "Ts") * ratio.denominator / ratio.numerator


def misdata(y, u=None, na=4, nb=2, iterations=30):
    """Fill NaN samples of the output y by iterating between an ARX fit and least-squares reconstruction.

    The input u (optional, no NaN allowed) enters the ARX model with nb terms and a one-sample
    delay-free start. na is the autoregressive order. Gaps are first interpolated linearly, then
    refined until the fill stops changing. The first and last sample of y must be present.

    Example: yf = misdata([1, 2, float('nan'), 4, 5, 4, 3, float('nan'), 1, 0, 1, 2, 3, 4, 3, 2], None, 2)
    """
    yv = np.asarray(y, dtype=float).ravel()
    if yv.size < 8 or np.isinf(yv).any():
        raise ValueError("y must contain at least 8 finite or NaN samples")
    missing = np.isnan(yv)
    if missing[0] or missing[-1]:
        raise ValueError("The first and last samples must not be missing")
    if not missing.any():
        return yv.copy()
    order = _orders([na], 1, "na")[0]
    terms = 0 if u is None else _orders([nb], 1, "nb")[0]
    uv = None
    if u is not None:
        uv = np.asarray(u, dtype=float).ravel()
        if uv.size != yv.size or not np.isfinite(uv).all():
            raise ValueError("u must be finite and as long as y")
    idx = np.arange(yv.size)
    work = yv.copy()
    work[missing] = np.interp(idx[missing], idx[~missing], yv[~missing])
    start = max(order, terms - 1 if terms else 0)
    rows = np.arange(start, yv.size)

    def design(series):
        cols = [-series[rows - i] for i in range(1, order + 1)]
        if terms:
            cols += [uv[rows - j] for j in range(terms)]
        return np.column_stack(cols) if cols else np.zeros((rows.size, 0))

    holes = np.nonzero(missing)[0]
    for _ in range(int(iterations)):
        theta = np.linalg.lstsq(design(work), work[rows], rcond=None)[0]
        a = np.r_[1.0, theta[:order]]
        b = theta[order:]
        # residual r_t = a * y_t - b * u_t is linear in the unknown samples
        mat = np.zeros((rows.size, holes.size))
        rhs = np.zeros(rows.size)
        known = work.copy()
        known[holes] = 0.0
        for k, t in enumerate(rows):
            val = 0.0
            for i, ai in enumerate(a):
                s = t - i
                if s >= 0:
                    pos = np.searchsorted(holes, s)
                    if pos < holes.size and holes[pos] == s:
                        mat[k, pos] += ai
                    else:
                        val += ai * known[s]
            if terms:
                val -= sum(b[j] * uv[t - j] for j in range(terms))
            rhs[k] = -val
        sol = np.linalg.lstsq(mat, rhs, rcond=None)[0]
        change = np.abs(sol - work[holes]).max()
        work[holes] = sol
        if change < 1e-12 * (1 + np.abs(work).max()):
            break
    return work


def _lag_matrix(v, lags):
    n = v.size
    return np.column_stack([np.r_[np.zeros(k), v[:n - k]] for k in lags])


def checkFeedback(y, u, lags=4, *, nargout=2):
    """Test for feedback from y to u with an F-test on whether past outputs help predict u.

    u(t) is regressed on its own lags and, in the full model, also on y(t-1)...y(t-lags);
    a small p-value (below 0.01) flags feedback. Returns the flag and the p-value. Needs an
    input that is not purely deterministic.

    Example: flag, p = checkFeedback([0, 1, 3, 4, 3, 1, 0, 2, 4, 3, 2, 1, 0, 1, 3, 4, 3, 1, 0, 2, 4, 3, 2, 1], [1, 2, 3, 1, 0, 2, 3, 1, 1, 2, 0, 3, 1, 2, 3, 1, 0, 2, 3, 1, 1, 2, 0, 3], 2, nargout=2)
    """
    from scipy.stats import f as fdist

    count = _count(nargout, 2)
    yv, uv = _pair(y, u)
    k = _orders([lags], 1, "lags")[0]
    if k < 1 or yv.size < 6 * k + 6:
        raise ValueError("Not enough samples for the requested number of lags")
    rows = np.arange(k, yv.size)
    target = uv[rows]
    restricted = np.column_stack([np.ones(rows.size)] + [uv[rows - i] for i in range(1, k + 1)])
    full = np.column_stack([restricted] + [yv[rows - i] for i in range(1, k + 1)])

    def rss(m):
        theta = np.linalg.lstsq(m, target, rcond=None)[0]
        e = target - m @ theta
        return float(e @ e)

    r0, r1 = rss(restricted), rss(full)
    dof = rows.size - full.shape[1]
    if dof < 1:
        raise ValueError("Not enough samples for the requested number of lags")
    if r1 <= 1e-14 * max(r0, 1e-300):
        p = 0.0
    else:
        stat = ((r0 - r1) / k) / (r1 / dof)
        p = float(fdist.sf(max(stat, 0.0), k, dof))
    return _outputs(count, bool(p < 0.01), p)


def advice(y, u, *, lags=4):
    """Summarize data quality for identification as a dictionary of simple diagnostics.

    Keys: PersistentExcitation (order of the input), SuggestedDelay (samples, from a low-order
    ARX scan), MeanToStdInput and MeanToStdOutput, OutlierCount (samples more than five
    robust standard deviations from the median), and FeedbackSuspected (checkFeedback result).
    The set of diagnostics is this program's own choice.

    Example: info = advice([0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3], [1, 2, 0, 1, 3, 2, 1, 0, 2, 1, 3, 0, 1, 2, 3, 1, 0, 2, 1, 3, 2, 0, 1, 2, 3, 1, 0, 2, 1, 3, 2, 0])
    """
    yv, uv = _pair(y, u)

    def mean_to_std(v):
        s = v.std()
        return float("inf") if s == 0 else float(abs(v.mean()) / s)

    def outliers(v):
        mad = np.median(np.abs(v - np.median(v))) * 1.4826
        return 0 if mad == 0 else int(np.count_nonzero(np.abs(v - np.median(v)) > 5 * mad))

    nk = delayest(yv, uv, 2, 2, min(10, max(yv.size // 4 - 3, 1)))
    flag, p = checkFeedback(yv, uv, lags, nargout=2)
    return {"PersistentExcitation": int(pexcit(uv)), "SuggestedDelay": int(nk),
            "MeanToStdInput": mean_to_std(uv), "MeanToStdOutput": mean_to_std(yv),
            "OutlierCount": outliers(yv) + outliers(uv), "FeedbackSuspected": flag, "FeedbackPValue": p}


def compare(y, u, model, k=np.inf, *, nargout=2):
    """Compare measured output with the k-step prediction (k = 1) or simulation (k = Inf) of a polynomial model.

    Returns the model output as a column and the fit in percent,
    100*(1 - norm(y - yhat)/norm(y - mean(y))). Only k = 1 and k = Inf are supported, because
    only these are implemented by pe.

    Example: yhat, fit = compare([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]), 1, nargout=2)
    """
    count = _count(nargout, 2)
    yv = _vec(y, "y")
    err = pe(y, u, model, k).ravel()
    yhat = yv - err
    scale = np.linalg.norm(yv - yv.mean())
    fit = float("-inf") if scale == 0 else float(100 * (1 - np.linalg.norm(err) / scale))
    return _outputs(count, yhat.reshape(-1, 1), fit)


def idfrd(response, frequency, Ts=0):
    """Create frequency-response data (dictionary with ResponseData, Frequency in rad/s and Ts).

    response is a vector of scalar responses or an outputs-by-inputs-by-frequencies array.

    Example: d = idfrd([1, 0.7, 0.3], [0.1, 1, 10])
    """
    return _frd_dict(response, frequency, Ts)


def _check_frd(d):
    if not isinstance(d, dict) or not {"ResponseData", "Frequency", "Ts"} <= d.keys():
        raise TypeError("Supply frequency-response data created by frd or idfrd")
    return d


def fselect(data, wmin, wmax=None):
    """Keep the frequencies in [wmin, wmax] of frequency-response data (a scalar keeps one exact frequency).

    Example: d = fselect(idfrd([1, 0.7, 0.3], [0.1, 1, 10]), 0.5, 5)
    """
    d = _check_frd(data)
    lo = _finite_scalar(wmin, "wmin")
    hi = lo if wmax is None else _finite_scalar(wmax, "wmax")
    if hi < lo:
        raise ValueError("wmax must not be smaller than wmin")
    w = d["Frequency"]
    keep = (w >= lo * (1 - 1e-12)) & (w <= hi * (1 + 1e-12)) if wmax is not None else np.isclose(w, lo)
    if not keep.any():
        raise ValueError("No frequency lies in the requested range")
    return _frd_dict(d["ResponseData"][:, :, keep], w[keep], d["Ts"])


def fcat(first, second):
    """Merge two frequency-response data sets with equal channel counts into one sorted set.

    Example: d = fcat(idfrd([1, 0.7], [0.1, 1]), idfrd([0.3], [10]))
    """
    a, b = _check_frd(first), _check_frd(second)
    if a["ResponseData"].shape[:2] != b["ResponseData"].shape[:2] or a["Ts"] != b["Ts"]:
        raise ValueError("Both data sets need the same channels and sample time")
    w = np.r_[a["Frequency"], b["Frequency"]]
    resp = np.concatenate((a["ResponseData"], b["ResponseData"]), axis=2)
    order = np.argsort(w, kind="stable")
    w, resp = w[order], resp[:, :, order]
    if np.any(np.diff(w) <= 0):
        raise ValueError("The data sets share a frequency")
    return _frd_dict(resp, w, a["Ts"])


def fdel(data, frequencies):
    """Remove the listed frequencies (matched within a relative 1e-9) from frequency-response data.

    Example: d = fdel(idfrd([1, 0.7, 0.3], [0.1, 1, 10]), 1)
    """
    d = _check_frd(data)
    drop = np.asarray(frequencies, dtype=float).ravel()
    w = d["Frequency"]
    remove = np.zeros(w.size, dtype=bool)
    for f in drop:
        remove |= np.isclose(w, f, rtol=1e-9, atol=0)
    if remove.all():
        raise ValueError("At least one frequency must remain")
    return _frd_dict(d["ResponseData"][:, :, ~remove], w[~remove], d["Ts"])


def spafdr(y, u, resol=None, w=None, Ts=1):
    """Estimate a frequency response with Hann smoothing of the cross- and auto-spectra of fixed width.

    G(w) = sum W*Y*conj(U) / sum W*|U|^2 over the DFT bins within resol (rad per time unit,
    default 8*2*pi/(N*Ts)) of each frequency in w (default 100 log-spaced points up to the
    Nyquist frequency). Returns frequency-response data for the scalar channel u to y.

    Example: g = spafdr(filter([0.5], [1, -0.5], idinput(512, 'rbs')), idinput(512, 'rbs'))
    """
    yv, uv = _pair(y, u)
    n = yv.size
    dt = _positive_scalar(Ts, "Ts")
    wd = 2 * np.pi * np.fft.rfftfreq(n, dt)
    width = 8 * 2 * np.pi / (n * dt) if resol is None else _positive_scalar(resol, "resol")
    freqs = (np.geomspace(2 * np.pi / (n * dt), np.pi / dt, 100) if w is None
             else np.asarray(w, dtype=float).ravel())
    if freqs.size == 0 or np.any(freqs <= 0) or np.any(np.diff(freqs) <= 0):
        raise ValueError("w must be positive and strictly increasing")
    yk, uk = np.fft.rfft(yv), np.fft.rfft(uv)
    out = np.empty(freqs.size, dtype=complex)
    for i, f in enumerate(freqs):
        weight = np.where(np.abs(wd - f) < width, 0.5 * (1 + np.cos(np.pi * (wd - f) / width)), 0.0)
        den = np.sum(weight * np.abs(uk) ** 2)
        out[i] = np.sum(weight * yk * np.conj(uk)) / den if den > 0 else np.nan
    if not np.isfinite(out).all():
        raise ValueError("The input has no power in part of the requested band; widen resol")
    return _frd_dict(out.reshape(1, 1, -1), freqs, 0.0) | {"Ts": dt}


def ivx(y, u, orders, x=None, Ts=1):
    """Estimate an ARX model by instrumental variables with a user-chosen instrument signal x.

    orders = [na nb nk]. The instruments are x delayed by nk, nk+1, ... (na+nb columns); x defaults
    to the input u. The estimate is consistent when x is uncorrelated with the output noise but
    correlated with the regressors. Returns an ARX-style model dictionary.

    Example: m = ivx([0, 1, 1.5, 1.2, 1.1, 1.0, 1.4, 1.2, 1.0, 1.1, 1.3, 1.2, 1.0, 1.1], [1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1], [1, 1, 1])
    """
    yv, uv = _pair(y, u)
    xv = uv if x is None else _vec(x, "x")
    if xv.size != yv.size:
        raise ValueError("x must be as long as y")
    na, nb, nk = _orders(orders, 3, "orders")
    if nb < 1:
        raise ValueError("nb must be at least one")
    start, target, phi = _regressors(yv, uv, na, nb, nk)
    lags = max(na + nb, 1)
    first = max(start, nk + lags - 1)
    rows = np.arange(first, yv.size)
    if rows.size < na + nb + 1:
        raise ValueError("Not enough data samples for the requested orders")
    target, phi = target[first - start:], phi[first - start:]
    z = np.column_stack([xv[rows - nk - i] for i in range(lags)])
    if np.linalg.matrix_rank(z.T @ phi) < phi.shape[1]:
        raise ValueError("The instruments do not span the regressors; use a richer signal")
    theta = np.linalg.solve(z.T @ phi, z.T @ target)
    resid_ = target - phi @ theta
    return _model(np.r_[1, theta[:na]], np.r_[np.zeros(nk), theta[na:]], 1, 1, 1, Ts,
                  resid_ @ resid_ / resid_.size, resid_.size, na + nb, "ivx", nk=nk)


def ivstruc(ye, ue, yv, uv, NN):
    """Compute validation losses of instrumental-variable ARX structures, one row [loss na nb nk] per row of NN.

    Models are estimated with ivx on (ye, ue) and scored by mean squared one-step error on (yv, uv).
    Structures for which the instruments are degenerate get an infinite loss.

    Example: V = ivstruc([0, 1, 1.5, 1.2, 1.1, 1.0, 1.4, 1.2, 1.0, 1.1, 1.3, 1.2, 1.0, 1.1, 1.2, 1.3], [1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0], [0, 1, 1.4, 1.3, 1.1, 1.1, 1.3, 1.2, 1.0, 1.1, 1.2, 1.2, 1.0, 1.1, 1.2, 1.2], [1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0], [[1, 1, 1], [2, 1, 1]])
    """
    y1, u1 = _pair(ye, ue)
    y2, u2 = _pair(yv, uv)
    structures = np.atleast_2d(np.asarray(NN, dtype=float))
    if structures.ndim != 2 or structures.shape[1] != 3:
        raise ValueError("NN must have three columns [na nb nk]")
    rows = []
    for na, nb, nk in structures:
        try:
            m = ivx(y1, u1, [na, nb, nk])
            theta = np.r_[m["A"].ravel()[1:], m["B"].ravel()[int(nk):]]
            _, tgt, ph = _regressors(y2, u2, int(na), int(nb), int(nk))
            e = tgt - ph @ theta
            loss = float(e @ e / e.size)
        except ValueError:
            loss = float("inf")
        rows.append([loss, na, nb, nk])
    return np.asarray(rows)


DATA_COMMANDS = (iddata, idpoly, polydata, idss, idssdata, getTrend, retrend, idfilt, idresamp, misdata,
                 checkFeedback, advice, compare, idfrd, fselect, fcat, fdel, spafdr, ivx, ivstruc)
