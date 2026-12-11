"""Financial econometrics (M39): volatility models and estimators, vector autoregressions and cointegration,
univariate time-series tools (autoregression, state-space trend models, filters, diagnostics, rolling statistics)."""

import math

import numpy as np
from scipy import linalg, optimize, signal, stats
from scipy.special import gammaln, ndtr

from .finance_util_m34 import choice, matrix, real, scalar, shaped, vector

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


# ---- shared helpers -----------------------------------------------------------------------------
def _int(value, name, minimum=0):
    arr = real(value, name)
    if arr.size != 1 or arr.reshape(-1)[0] != int(arr.reshape(-1)[0]) or int(arr.reshape(-1)[0]) < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(arr.reshape(-1)[0])


def _ols(design, target):
    """Ordinary least squares: coefficients, standard errors, residuals, residual variance, (X'X)^-1."""
    n, m = design.shape
    if n <= m:
        raise ValueError("Too few observations for the number of regressors")
    beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < m:
        raise ValueError("The regressors are linearly dependent")
    resid = target - design @ beta
    s2 = float(resid @ resid) / (n - m)
    inverse = np.linalg.inv(design.T @ design)
    return beta, np.sqrt(s2 * np.diag(inverse)), resid, s2, inverse


def _rolling(function, window, *arrays):
    n = len(arrays[0])
    if window < 2 or window > n:
        raise ValueError("Window must be an integer between 2 and the series length")
    return np.array([function(*[a[i:i + window] for a in arrays]) for i in range(n - window + 1)])


def _same_length(*pairs):
    sizes = {len(a) for a in pairs}
    if len(sizes) != 1:
        raise ValueError("All input series must have the same length")


def _dict_field(fit, key, what):
    if not isinstance(fit, dict) or key not in fit:
        raise ValueError(f"Fit must be a dict returned by {what}")
    return fit[key]


# ==== Category 1: volatility ======================================================================
# ---- GARCH family: shared machinery -------------------------------------------------------------
def _expected_abs(dist, nu):
    if dist == "gaussian":
        return _SQRT_2_OVER_PI
    return 2 * math.sqrt(nu - 2) * math.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / (math.sqrt(math.pi) * (nu - 1))


def _theta(spec, default_model=None):
    """Normalise a fit dict (or a partial parameter dict) to arrays."""
    if not isinstance(spec, dict) or "Omega" not in spec:
        raise ValueError("Fit must be a dict with at least Omega, Alpha and Beta (as returned by garchfit)")
    model = choice(spec.get("Model", default_model or "garch"), ("garch", "gjr", "egarch"), "Model")
    dist = choice(spec.get("Dist", "gaussian"), ("gaussian", "t"), "Dist")
    alpha = np.atleast_1d(real(spec.get("Alpha", [0.0]), "Alpha"))
    beta = np.atleast_1d(real(spec.get("Beta", [0.0]), "Beta"))
    xi = np.atleast_1d(real(spec.get("Leverage", np.zeros(alpha.size)), "Leverage"))
    if xi.size != alpha.size:
        raise ValueError("Leverage must have the same length as Alpha")
    nu = None
    if dist == "t":
        nu = scalar(spec.get("DoF"), "DoF") if spec.get("DoF") is not None else 8.0
        if nu <= 2:
            raise ValueError("DoF must exceed 2")
    return {"model": model, "dist": dist, "mu": float(real(spec.get("Mu", 0.0), "Mu")), "omega": scalar(spec["Omega"], "Omega"),
            "alpha": alpha, "beta": beta, "xi": xi if model != "garch" else np.zeros(alpha.size), "nu": nu}


def _persistence(th):
    if th["model"] == "egarch":
        return float(np.sum(th["beta"]))
    extra = 0.5 * np.sum(th["xi"]) if th["model"] == "gjr" else 0.0
    return float(np.sum(th["alpha"]) + np.sum(th["beta"]) + extra)


def _start_variance(th):
    if th["model"] == "egarch":
        denom = 1 - np.sum(th["beta"])
        return math.exp(min(th["omega"] / denom, 50)) if denom > 1e-8 else 1.0
    denom = 1 - _persistence(th)
    return th["omega"] / denom if denom > 1e-8 else th["omega"]


def _garch_filter(th, eps, sig0):
    """Conditional variances for GARCH / GJR by a linear recursive filter."""
    n, p, q = len(eps), len(th["beta"]), len(th["alpha"])
    e2 = np.concatenate((np.full(q, sig0), eps ** 2))
    neg = np.concatenate((np.full(q, 0.5 * sig0), eps ** 2 * (eps < 0)))
    u = np.full(n, th["omega"])
    for j in range(1, q + 1):
        u = u + th["alpha"][j - 1] * e2[q - j:q - j + n] + th["xi"][j - 1] * neg[q - j:q - j + n]
    denominator = np.concatenate(([1.0], -th["beta"]))
    zi = signal.lfiltic([1.0], denominator, np.full(p, sig0))
    return signal.lfilter([1.0], denominator, u, zi=zi)[0]


def _egarch_filter(th, eps, sig0):
    p, q = len(th["beta"]), len(th["alpha"])
    ez = _expected_abs(th["dist"], th["nu"])
    beta, alpha, xi, omega = th["beta"].tolist(), th["alpha"].tolist(), th["xi"].tolist(), th["omega"]
    logs = [math.log(sig0)] * p
    zs = [0.0] * q
    out = np.empty(len(eps))
    for t, e in enumerate(eps.tolist()):
        value = omega
        for i in range(p):
            value += beta[i] * logs[-1 - i]
        for j in range(q):
            z = zs[-1 - j]
            value += alpha[j] * (abs(z) - ez) + xi[j] * z
        value = min(max(value, -40.0), 40.0)
        logs.append(value)
        s = math.exp(value)
        out[t] = s
        zs.append(e / math.sqrt(s))
    return out


def _variance(th, eps, sig0):
    return _egarch_filter(th, eps, sig0) if th["model"] == "egarch" else _garch_filter(th, eps, sig0)


def _loglik(th, eps, s):
    z2 = eps ** 2 / s
    if th["dist"] == "gaussian":
        return float(-0.5 * np.sum(math.log(2 * math.pi) + np.log(s) + z2))
    nu = th["nu"]
    const = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    return float(len(eps) * const - 0.5 * np.sum(np.log(s)) - (nu + 1) / 2 * np.sum(np.log1p(z2 / (nu - 2))))


def _unpack(x, model, dist, p, q):
    i = 0
    mu, omega = float(x[0]), float(x[1])
    beta = np.array(x[2:2 + p])
    alpha = np.array(x[2 + p:2 + p + q])
    i = 2 + p + q
    xi = np.array(x[i:i + q]) if model != "garch" else np.zeros(q)
    i += q if model != "garch" else 0
    nu = float(x[i]) if dist == "t" else None
    return {"model": model, "dist": dist, "mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "xi": xi, "nu": nu}


def _fit_garch_family(returns, model, p, q, dist):
    y = vector(returns, "Returns", 30)
    p, q = _int(p, "P", 1), _int(q, "Q", 1)
    dist = choice(dist, ("gaussian", "t"), "Dist")
    sd = float(np.std(y))
    if sd == 0:
        raise ValueError("Returns must not be constant")
    ys = y / sd
    sig0 = float(np.var(ys))
    ncoef = 2 + p + q + (q if model != "garch" else 0) + (1 if dist == "t" else 0)

    def negll(x):
        th = _unpack(x, model, dist, p, q)
        try:
            eps = ys - th["mu"]
            s = _variance(th, eps, sig0)
            if not np.all(np.isfinite(s)) or np.any(s <= 0):
                return 1e10
            value = -_loglik(th, eps, s) / len(ys)
        except (OverflowError, ValueError, FloatingPointError):
            return 1e10
        return value if np.isfinite(value) else 1e10

    best = None
    for persistence in (0.9, 0.6):
        x0 = [float(np.mean(ys)), (1 - persistence) if model != "egarch" else 0.0]
        if model == "egarch":
            x0 += [persistence / p] * p + [0.1 / q] * q + [-0.03 / q] * q
        else:
            x0 += [(persistence - 0.1) / p] * p + [0.05 / q] * q
            if model == "gjr":
                x0 += [0.04 / q] * q
                x0[2 + p:2 + p + q] = [0.03 / q] * q
        if dist == "t":
            x0.append(8.0)
        bounds = [(None, None), (1e-10, None) if model != "egarch" else (None, None)]
        bounds += [(0.0, 0.9999) if model != "egarch" else (-0.999, 0.999)] * p
        bounds += [(0.0, 1.0) if model != "egarch" else (-5.0, 5.0)] * q
        if model != "garch":
            bounds += [(-1.0, 1.0) if model == "gjr" else (-5.0, 5.0)] * q
        if dist == "t":
            bounds.append((2.1, 200.0))
        if model == "egarch":
            result = optimize.minimize(negll, x0, method="L-BFGS-B", bounds=bounds)
        else:
            def persist_slack(x):
                return 0.9999 - _persistence(_unpack(x, model, dist, p, q))

            constraints = [{"type": "ineq", "fun": persist_slack}]
            if model == "gjr":
                constraints.append({"type": "ineq", "fun": lambda x: x[2 + p:2 + p + q] + x[2 + p + q:2 + p + 2 * q]})
            result = optimize.minimize(negll, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                                       options={"maxiter": 300, "ftol": 1e-10})
        if best is None or result.fun < best.fun:
            best = result
    th = _unpack(best.x, model, dist, p, q)
    th["mu"] = float(th["mu"] * sd)
    th["omega"] = th["omega"] * sd * sd if model != "egarch" else th["omega"] + (1 - np.sum(th["beta"])) * math.log(sd * sd)
    eps = y - th["mu"]
    sig0_orig = float(np.var(y))
    s = _variance(th, eps, sig0_orig)
    ll = _loglik(th, eps, s)
    persistence = _persistence(th)
    unconditional = None
    if model != "egarch" and persistence < 1:
        unconditional = th["omega"] / (1 - persistence)
    n = len(y)
    return {"Model": model, "Dist": dist, "P": p, "Q": q, "Mu": th["mu"], "Omega": float(th["omega"]),
            "Beta": th["beta"], "Alpha": th["alpha"], "Leverage": th["xi"], "DoF": th["nu"],
            "LogLikelihood": ll, "AIC": -2 * ll + 2 * ncoef, "BIC": -2 * ll + ncoef * math.log(n), "NumParams": ncoef,
            "Persistence": persistence, "UncondVariance": unconditional, "Variance": s, "Residuals": eps,
            "StdResiduals": eps / np.sqrt(s), "Converged": bool(best.success)}


def garchfit(Returns, P=1, Q=1, *, Dist="gaussian"):
    """GARCH(P,Q) with constant mean fitted by maximum likelihood (Dist 'gaussian' or Student 't').

    r_t = Mu + e_t, e_t = sqrt(s_t) z_t, s_t = Omega + sum Beta_i s_(t-i) + sum Alpha_j e_(t-j)^2; pre-sample
    values equal the sample variance. Returns a dict with Mu, Omega, Alpha, Beta, DoF, LogLikelihood, AIC, BIC,
    Variance, StdResiduals and more.

    Example: garchfit(garchsim({"Omega": 1e-5, "Alpha": [0.08], "Beta": [0.9]}, 400, 1)[0])
    """
    return _fit_garch_family(Returns, "garch", P, Q, Dist)


def gjrfit(Returns, P=1, Q=1, *, Dist="gaussian"):
    """GJR-GARCH(P,Q) with leverage term fitted by maximum likelihood (Dist 'gaussian' or Student 't').

    s_t = Omega + sum Beta_i s_(t-i) + sum (Alpha_j + Leverage_j * 1[e_(t-j)<0]) e_(t-j)^2.

    Example: gjrfit(garchsim({"Model": "gjr", "Omega": 1e-5, "Alpha": [0.03], "Leverage": [0.08], "Beta": [0.88]}, 400, 2)[0])
    """
    return _fit_garch_family(Returns, "gjr", P, Q, Dist)


def egarchfit(Returns, P=1, Q=1, *, Dist="gaussian"):
    """EGARCH(P,Q) fitted by maximum likelihood (Dist 'gaussian' or Student 't').

    ln s_t = Omega + sum Beta_i ln s_(t-i) + sum Alpha_j (|z_(t-j)| - E|z|) + Leverage_j z_(t-j), z standardized.

    Example: egarchfit(garchsim({"Model": "egarch", "Omega": -0.2, "Alpha": [0.15], "Leverage": [-0.05], "Beta": [0.97]}, 400, 3)[0])
    """
    return _fit_garch_family(Returns, "egarch", P, Q, Dist)


def garchsim(Fit, NumObs, Seed=0, NumPaths=1):
    """Simulate returns and conditional variances from a fitted (or hand-written) GARCH/GJR/EGARCH parameter dict.

    Fit needs Omega, Alpha, Beta and optionally Mu, Leverage, Model ('garch', 'gjr', 'egarch'), Dist and DoF. The
    pre-sample variance is the unconditional one. Returns (Returns, Variance), each NumObs long (NumObs x NumPaths
    for several paths).

    Example: garchsim({"Omega": 1e-5, "Alpha": [0.08], "Beta": [0.9]}, 5, 7)
    """
    th = _theta(Fit)
    n, paths = _int(NumObs, "NumObs", 1), _int(NumPaths, "NumPaths", 1)
    rng = np.random.default_rng(_int(Seed, "Seed", 0))
    if th["dist"] == "gaussian":
        z = rng.standard_normal((n, paths))
    else:
        z = rng.standard_t(th["nu"], (n, paths)) * math.sqrt((th["nu"] - 2) / th["nu"])
    p, q = len(th["beta"]), len(th["alpha"])
    sig0 = _start_variance(th)
    ez = _expected_abs(th["dist"], th["nu"])
    eps = np.empty((n, paths))
    var = np.empty((n, paths))
    if th["model"] == "egarch":
        logs = [np.full(paths, math.log(sig0))] * p
        zs = [np.zeros(paths)] * q
    else:
        e2 = [np.full(paths, sig0)] * q
        neg = [np.full(paths, 0.5 * sig0)] * q
        sv = [np.full(paths, sig0)] * p
    for t in range(n):
        if th["model"] == "egarch":
            value = np.full(paths, th["omega"])
            for i in range(p):
                value = value + th["beta"][i] * logs[-1 - i]
            for j in range(q):
                value = value + th["alpha"][j] * (np.abs(zs[-1 - j]) - ez) + th["xi"][j] * zs[-1 - j]
            logs.append(np.clip(value, -40.0, 40.0))
            s = np.exp(logs[-1])
        else:
            s = np.full(paths, th["omega"])
            for i in range(p):
                s = s + th["beta"][i] * sv[-1 - i]
            for j in range(q):
                s = s + th["alpha"][j] * e2[-1 - j] + th["xi"][j] * neg[-1 - j]
            sv.append(s)
        e = np.sqrt(s) * z[t]
        if th["model"] == "egarch":
            zs.append(z[t])
        else:
            e2.append(e * e)
            neg.append(e * e * (e < 0))
        var[t] = s
        eps[t] = e
    returns = th["mu"] + eps
    if paths == 1:
        return returns[:, 0], var[:, 0]
    return returns, var


def garchforecast(Fit, Horizon, *, Kind="mean"):
    """Conditional variance forecasts for horizons 1..Horizon from a garchfit/gjrfit/egarchfit dict.

    GARCH and GJR use the exact recursion with E[e^2] = s. EGARCH (P = Q = 1) uses the exact Gaussian expectation
    (Kind 'mean') or exp of the expected log variance (Kind 'median', any distribution).

    Example: garchforecast(garchfit(garchsim({"Omega": 1e-5, "Alpha": [0.08], "Beta": [0.9]}, 400, 1)[0]), 10)
    """
    th = _theta(Fit)
    kind = choice(Kind, ("mean", "median"), "Kind")
    h = _int(Horizon, "Horizon", 1)
    eps = vector(_dict_field(Fit, "Residuals", "garchfit"), "Residuals")
    svar = vector(_dict_field(Fit, "Variance", "garchfit"), "Variance")
    p, q = len(th["beta"]), len(th["alpha"])
    if th["model"] != "egarch":
        s_hist = list(svar[-p:])
        # observed shocks carry their own leverage indicator; future ones use alpha + xi/2
        out = []
        future_s = []
        for step in range(1, h + 1):
            value = th["omega"]
            for i in range(1, p + 1):
                value += th["beta"][i - 1] * (future_s[-i] if step - i >= 1 else s_hist[-(i - step + 1)])
            for j in range(1, q + 1):
                if step - j >= 1:
                    value += (th["alpha"][j - 1] + 0.5 * th["xi"][j - 1]) * future_s[-j]
                else:
                    e = eps[-(j - step + 1)]
                    value += (th["alpha"][j - 1] + th["xi"][j - 1] * (e < 0)) * e * e
            future_s.append(value)
            out.append(value)
        return np.array(out)
    if p != 1 or q != 1:
        raise ValueError("EGARCH forecasts are available for P = Q = 1")
    if kind == "mean" and th["dist"] != "gaussian":
        raise ValueError("EGARCH mean forecasts need Gaussian innovations; use Kind='median' for t innovations")
    ez = _expected_abs(th["dist"], th["nu"])
    g, a, xi, omega = th["beta"][0], th["alpha"][0], th["xi"][0], th["omega"]
    z_last = eps[-1] / math.sqrt(svar[-1])
    ln1 = omega + g * math.log(svar[-1]) + a * (abs(z_last) - ez) + xi * z_last
    out = []
    for step in range(1, h + 1):
        base = g ** (step - 1) * ln1 + omega * sum(g ** k for k in range(step - 1))
        value = base
        if kind == "mean":
            log_mgf = 0.0
            for j in range(1, step):
                c = g ** (step - 1 - j)
                x, y_ = c * a, c * xi
                log_mgf += (-x * ez + math.log(math.exp((x + y_) ** 2 / 2) * ndtr(x + y_)
                                               + math.exp((x - y_) ** 2 / 2) * ndtr(x - y_)))
            value = base + log_mgf
        out.append(math.exp(value))
    return np.array(out)


def ewmavol(Returns, Lambda=0.94, InitVar=None):
    """Exponentially weighted (RiskMetrics) volatility series: s_t = Lambda s_(t-1) + (1 - Lambda) r_(t-1)^2.

    The series holds the one-step-ahead volatility known before each return. The start value InitVar defaults to
    the mean squared value of the first (up to 20) returns.

    Example: ewmavol([0.01, -0.02, 0.015, -0.005, 0.03, -0.012], 0.94)
    """
    r = vector(Returns, "Returns", 2)
    lam = scalar(Lambda, "Lambda")
    if not 0 < lam < 1:
        raise ValueError("Lambda must lie in (0, 1)")
    start = float(np.mean(r[:20] ** 2)) if InitVar is None else scalar(InitVar, "InitVar")
    if start <= 0:
        raise ValueError("InitVar must be positive")
    s = np.empty(len(r))
    s[0] = start
    for t in range(1, len(r)):
        s[t] = lam * s[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(s)


def ewmacov(Returns, Lambda=0.94):
    """Exponentially weighted covariance matrices S_t = Lambda S_(t-1) + (1 - Lambda) r_(t-1) r_(t-1)' as a T x k x k array.

    S_1 is the mean outer product of the first (up to 20) return rows (means are not removed).

    Example: ewmacov([[0.01, 0.02], [-0.02, -0.01], [0.015, 0.01], [0.0, -0.03], [0.02, 0.01]], 0.9)
    """
    r = matrix(Returns, "Returns", 2)
    lam = scalar(Lambda, "Lambda")
    if not 0 < lam < 1:
        raise ValueError("Lambda must lie in (0, 1)")
    head = r[:20]
    out = np.empty((len(r), r.shape[1], r.shape[1]))
    out[0] = head.T @ head / len(head)
    for t in range(1, len(r)):
        out[t] = lam * out[t - 1] + (1 - lam) * np.outer(r[t - 1], r[t - 1])
    return out


def volhalflife(Persistence):
    """Half-life of a volatility shock in periods, ln(0.5) / ln(Persistence), for persistence in (0, 1).

    Example: volhalflife(0.98)
    """
    p = real(Persistence, "Persistence")
    if np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("Persistence must lie in (0, 1)")
    return shaped(np.log(0.5) / np.log(p))


def signbiastest(StdResiduals):
    """Engle-Ng sign-bias test on standardized residuals (joint LM test, 3 degrees of freedom).

    Regresses z_t^2 on a constant, 1[z_(t-1)<0], 1[z_(t-1)<0] z_(t-1) and 1[z_(t-1)>=0] z_(t-1); the statistic is
    n R^2. Returns a dict with Statistic, PValue, DF and Reject (5%).

    Example: signbiastest(garchfit(garchsim({"Omega": 1e-5, "Alpha": [0.08], "Beta": [0.9]}, 400, 1)[0])["StdResiduals"])
    """
    z = vector(StdResiduals, "StdResiduals", 20)
    prev = z[:-1]
    neg = (prev < 0).astype(float)
    design = np.column_stack((np.ones(prev.size), neg, neg * prev, (1 - neg) * prev))
    target = z[1:] ** 2
    _, _, resid, _, _ = _ols(design, target)
    r2 = 1 - float(resid @ resid) / float(np.sum((target - target.mean()) ** 2))
    stat = prev.size * r2
    p = float(stats.chi2.sf(stat, 3))
    return {"Statistic": stat, "PValue": p, "DF": 3, "Reject": bool(p < 0.05)}


# ---- range-based and realized estimators --------------------------------------------------------
def _positive_series(*named):
    arrays = [vector(v, n, 2) for n, v in named]
    _same_length(*arrays)
    for (n, _), a in zip(named, arrays):
        if np.any(a <= 0):
            raise ValueError(f"{n} must be positive")
    return arrays


def _ohlc(open_, high, low, close):
    o, h, l, c = _positive_series(("Open", open_), ("High", high), ("Low", low), ("Close", close))
    if np.any(h < l) or np.any(h < np.maximum(o, c)) or np.any(l > np.minimum(o, c)):
        raise ValueError("Each bar needs Low <= Open, Close <= High")
    return o, h, l, c


def _annualized(per_bar, scale, window):
    s = scalar(scale, "Scale")
    if s <= 0:
        raise ValueError("Scale must be positive")
    if window is None:
        return float(math.sqrt(s * np.mean(per_bar)))
    return np.sqrt(s * _rolling(np.mean, _int(window, "Window", 2), per_bar))


def parkinsonvol(High, Low, Scale=252, Window=None):
    """Parkinson high-low volatility, annualized by Scale (a scalar, or a rolling series if Window is given).

    Per-bar variance is ln(H/L)^2 / (4 ln 2).

    Example: parkinsonvol([101, 102.5, 101.8, 103], [99, 100.2, 100.1, 101.5], 252)
    """
    h, l = _positive_series(("High", High), ("Low", Low))
    if np.any(h < l):
        raise ValueError("High must not be below Low")
    return _annualized(np.log(h / l) ** 2 / (4 * math.log(2)), Scale, Window)


def garmanklassvol(Open, High, Low, Close, Scale=252, Window=None):
    """Garman-Klass OHLC volatility, annualized by Scale (a scalar, or a rolling series if Window is given).

    Per-bar variance is 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2.

    Example: garmanklassvol([100, 101, 102, 101.5], [101, 102.5, 103, 103], [99, 100.2, 101.2, 101.1], [100.8, 101.9, 101.6, 102.7])
    """
    o, h, l, c = _ohlc(Open, High, Low, Close)
    per_bar = 0.5 * np.log(h / l) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
    return _annualized(per_bar, Scale, Window)


def _rs_bar(o, h, l, c):
    return np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)


def rogerssatchellvol(Open, High, Low, Close, Scale=252, Window=None):
    """Rogers-Satchell volatility (allows a drift), annualized by Scale (a scalar, or a rolling series with Window).

    Per-bar variance is ln(H/C) ln(H/O) + ln(L/C) ln(L/O).

    Example: rogerssatchellvol([100, 101, 102, 101.5], [101, 102.5, 103, 103], [99, 100.2, 101.2, 101.1], [100.8, 101.9, 101.6, 102.7])
    """
    o, h, l, c = _ohlc(Open, High, Low, Close)
    return _annualized(_rs_bar(o, h, l, c), Scale, Window)


def _yz_variance(over, intra, rs):
    m = len(over)
    k = 0.34 / (1.34 + (m + 1) / (m - 1))
    return float(np.var(over, ddof=1) + k * np.var(intra, ddof=1) + (1 - k) * np.mean(rs))


def yangzhangvol(Open, High, Low, Close, Scale=252, Window=None):
    """Yang-Zhang volatility from overnight, open-to-close and Rogers-Satchell variances (needs at least 3 bars).

    Variance = Var(overnight) + k Var(open-close) + (1 - k) mean(RS) with k = 0.34 / (1.34 + (m + 1) / (m - 1)) for
    m usable bars (bars 2..n); annualized by Scale; scalar, or a rolling series if Window (in usable bars) is given.

    Example: yangzhangvol([100, 101, 102, 101.5, 102.4], [101, 102.5, 103, 103, 103.1], [99, 100.2, 101.2, 101.1, 101.9], [100.8, 101.9, 101.6, 102.7, 102.2])
    """
    o, h, l, c = _ohlc(Open, High, Low, Close)
    if len(o) < 3:
        raise ValueError("At least 3 bars are required")
    over = np.log(o[1:] / c[:-1])
    intra = np.log(c[1:] / o[1:])
    rs = _rs_bar(o[1:], h[1:], l[1:], c[1:])
    s = scalar(Scale, "Scale")
    if s <= 0:
        raise ValueError("Scale must be positive")
    if Window is None:
        return float(math.sqrt(s * _yz_variance(over, intra, rs)))
    return np.sqrt(s * _rolling(_yz_variance, _int(Window, "Window", 3), over, intra, rs))


def realizedvar(Returns):
    """Realized variance: the sum of squared intraperiod returns.

    Example: realizedvar([0.001, -0.002, 0.0015, -0.0005, 0.003])
    """
    return float(np.sum(vector(Returns, "Returns") ** 2))


def bipowervar(Returns):
    """Bipower variation (pi/2) sum |r_t||r_(t-1)|, a jump-robust estimate of integrated variance.

    Example: bipowervar([0.001, -0.002, 0.0015, -0.0005, 0.003])
    """
    r = np.abs(vector(Returns, "Returns", 2))
    return float(math.pi / 2 * np.sum(r[1:] * r[:-1]))


def semivariance(Returns):
    """Realized semivariances (Downside, Upside): sums of squared negative and of squared positive returns.

    Example: semivariance([0.001, -0.002, 0.0015, -0.0005, 0.003])
    """
    r = vector(Returns, "Returns")
    return float(np.sum(r[r < 0] ** 2)), float(np.sum(r[r > 0] ** 2))


def jumptest(Returns, Alpha=0.05):
    """Ratio jump test (Barndorff-Nielsen/Shephard, Huang-Tauchen form) for intraperiod returns (at least 5).

    RJ = (RV - BV) / RV is standardized with tripower quarticity; the one-sided p-value uses the normal law. Returns a
    dict with Statistic, PValue, Reject, RealizedVar, BipowerVar and JumpShare.

    Example: jumptest([0.001, -0.002, 0.0015, -0.0005, 0.003, 0.0008, -0.0012, 0.02, 0.0004, -0.001])
    """
    r = vector(Returns, "Returns", 5)
    alpha = scalar(Alpha, "Alpha")
    if not 0 < alpha < 1:
        raise ValueError("Alpha must lie in (0, 1)")
    n = len(r)
    rv, bv = float(np.sum(r ** 2)), bipowervar(r)
    if rv <= 0 or bv <= 0:
        raise ValueError("Returns must contain nonzero values")
    mu43 = 2 ** (2 / 3) * math.exp(gammaln(7 / 6) - gammaln(0.5))
    a = np.abs(r) ** (4 / 3)
    tp = n * mu43 ** -3 * n / (n - 2) * float(np.sum(a[2:] * a[1:-1] * a[:-2]))
    share = (rv - bv) / rv
    denominator = math.sqrt((math.pi ** 2 / 4 + math.pi - 5) / n * max(1.0, tp / bv ** 2))
    stat = share / denominator
    p = float(stats.norm.sf(stat))
    return {"Statistic": stat, "PValue": p, "Reject": bool(p < alpha), "RealizedVar": rv, "BipowerVar": bv,
            "JumpShare": share}


def rollingvol(Returns, Window, Scale=252):
    """Rolling sample standard deviation of returns (n-1 divisor) scaled by sqrt(Scale); length n - Window + 1.

    Example: rollingvol([0.01, -0.02, 0.015, -0.005, 0.03, -0.012, 0.004], 4, 252)
    """
    r = vector(Returns, "Returns", 2)
    s = scalar(Scale, "Scale")
    if s <= 0:
        raise ValueError("Scale must be positive")
    return math.sqrt(s) * _rolling(lambda w: float(np.std(w, ddof=1)), _int(Window, "Window", 2), r)


# ==== Category 2: VAR and cointegration ============================================================
def _deterministics(trend, rows):
    """Deterministic columns for time indices `rows` (1-based)."""
    cols = []
    if trend in ("const", "trend"):
        cols.append(np.ones(len(rows)))
    if trend == "trend":
        cols.append(np.asarray(rows, dtype=float))
    return np.column_stack(cols) if cols else np.zeros((len(rows), 0))


def _var_design(y, p, trend, start):
    t_total, k = y.shape
    rows = np.arange(start, t_total)
    lags = np.column_stack([y[rows - l] for l in range(1, p + 1)])
    return np.column_stack((lags, _deterministics(trend, rows + 1))), y[rows]


def _var_estimate(y, p, trend, start=None):
    start = p if start is None else start
    design, target = _var_design(y, p, trend, start)
    k = y.shape[1]
    if len(target) <= design.shape[1] + 1:
        raise ValueError("Too few observations for this lag order")
    b, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("The regressors are linearly dependent")
    resid = target - design @ b
    return b.T, resid, design


def _trend_choice(trend):
    return choice(trend, ("none", "const", "trend"), "Trend")


def varfit(Y, P, Trend="const"):
    """Vector autoregression of order P by least squares; Trend is 'none', 'const' or 'trend' (constant + linear).

    Returns a dict: Coefficients (P x k x k, element [l,i,j] is the effect of y_j at lag l+1 on y_i), Const, TrendCoef,
    Sigma (degrees-of-freedom corrected), SigmaML, Residuals, TStat (k x (kP + deterministics)), LogLikelihood and the
    criteria AIC, BIC, HQC (ln|SigmaML| + penalty * m / T), plus Last, NumTotal and P for forecasting.

    Example: varfit([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 61)], 2)
    """
    y = matrix(Y, "Y", 5, 1)
    p = _int(P, "P", 1)
    trend = _trend_choice(Trend)
    t_total, k = y.shape
    b, resid, design = _var_estimate(y, p, trend)
    teff, m = len(resid), design.shape[1]
    sigma_ml = resid.T @ resid / teff
    sigma = resid.T @ resid / (teff - m)
    inverse = np.linalg.inv(design.T @ design)
    se = np.sqrt(np.outer(np.diag(sigma), np.diag(inverse)))
    sign, logdet = np.linalg.slogdet(sigma_ml)
    if sign <= 0:
        raise ValueError("The residual covariance is singular")
    count = k * m
    coefficients = np.stack([b[:, l * k:(l + 1) * k] for l in range(p)])
    nd = m - k * p
    const = b[:, k * p] if trend != "none" else np.zeros(k)
    tcoef = b[:, k * p + 1] if trend == "trend" else np.zeros(k)
    return {"Coefficients": coefficients, "Const": const, "TrendCoef": tcoef, "Sigma": sigma, "SigmaML": sigma_ml,
            "Residuals": resid, "TStat": b / se, "LogLikelihood": float(-teff / 2 * (k * math.log(2 * math.pi) + logdet + k)),
            "AIC": float(logdet + 2 * count / teff), "BIC": float(logdet + math.log(teff) * count / teff),
            "HQC": float(logdet + 2 * math.log(math.log(teff)) * count / teff), "NumObs": teff, "P": p,
            "Trend": trend, "Last": y[-p:], "NumTotal": t_total, "NumDeterministic": nd}


def _check_var(fit):
    for key in ("Coefficients", "Const", "TrendCoef", "Sigma", "Last", "NumTotal"):
        _dict_field(fit, key, "varfit")
    a = np.asarray(fit["Coefficients"], dtype=float)
    return a, np.asarray(fit["Const"], dtype=float), np.asarray(fit["TrendCoef"], dtype=float), \
        np.asarray(fit["Sigma"], dtype=float), np.asarray(fit["Last"], dtype=float), int(fit["NumTotal"])


def varselect(Y, MaxLag, Trend="const"):
    """Lag-order selection for a VAR: criteria for lags 1..MaxLag on the common sample (observations after MaxLag).

    Returns a dict with AIC, BIC, HQC (arrays over the lags) and the chosen lags AICLag, BICLag, HQCLag.

    Example: varselect([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 81)], 4)
    """
    y = matrix(Y, "Y", 10, 1)
    max_lag = _int(MaxLag, "MaxLag", 1)
    trend = _trend_choice(Trend)
    k = y.shape[1]
    aic, bic, hqc = [], [], []
    for p in range(1, max_lag + 1):
        b, resid, design = _var_estimate(y, p, trend, start=max_lag)
        teff = len(resid)
        sign, logdet = np.linalg.slogdet(resid.T @ resid / teff)
        if sign <= 0:
            raise ValueError("The residual covariance is singular")
        count = k * design.shape[1]
        aic.append(logdet + 2 * count / teff)
        bic.append(logdet + math.log(teff) * count / teff)
        hqc.append(logdet + 2 * math.log(math.log(teff)) * count / teff)
    out = {"AIC": np.array(aic), "BIC": np.array(bic), "HQC": np.array(hqc)}
    for name in ("AIC", "BIC", "HQC"):
        out[name + "Lag"] = int(np.argmin(out[name]) + 1)
    return out


def varforecast(Fit, Horizon):
    """Point forecasts (Horizon x k) from a varfit dict; the linear trend continues from the end of the sample.

    Example: varforecast(varfit([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 61)], 2), 3)
    """
    a, const, tcoef, _, last, total = _check_var(Fit)
    h = _int(Horizon, "Horizon", 1)
    p = a.shape[0]
    hist = [row for row in last]
    out = []
    for step in range(1, h + 1):
        value = const + tcoef * (total + step)
        for l in range(1, p + 1):
            value = value + a[l - 1] @ hist[-l]
        hist.append(value)
        out.append(value)
    return np.array(out)


def _var_irf(a, horizon):
    p, k = a.shape[0], a.shape[1]
    phi = [np.eye(k)]
    for h in range(1, horizon + 1):
        phi.append(sum(a[i - 1] @ phi[h - i] for i in range(1, min(h, p) + 1)))
    return np.array(phi)


def varirf(Fit, Horizon, Orthogonalized=True):
    """Impulse responses of a varfit dict as an array (Horizon+1) x k x k; element [h,i,j] is the response of variable i
    at step h to shock j.

    Orthogonalized (default) uses the Cholesky factor of Sigma (variable ordering matters); otherwise unit shocks.

    Example: varirf(varfit([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 61)], 2), 6)
    """
    a, _, _, sigma, _, _ = _check_var(Fit)
    phi = _var_irf(a, _int(Horizon, "Horizon", 0))
    if Orthogonalized:
        phi = phi @ np.linalg.cholesky(sigma)
    return phi


def varfevd(Fit, Horizon):
    """Forecast-error variance decomposition of a varfit dict (Cholesky identification): array Horizon x k x k.

    Element [h-1,i,j] is the share of the h-step forecast-error variance of variable i caused by shock j; shares sum
    to one over j.

    Example: varfevd(varfit([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 61)], 2), 6)
    """
    a, _, _, sigma, _, _ = _check_var(Fit)
    h = _int(Horizon, "Horizon", 1)
    theta = _var_irf(a, h - 1) @ np.linalg.cholesky(sigma)
    mse = np.cumsum(theta ** 2, axis=0)
    return mse / mse.sum(axis=2, keepdims=True)


def varsim(Fit, NumObs, Seed=0):
    """Simulate NumObs observations from a varfit dict (Gaussian shocks with covariance Sigma, started at the last
    observations of the fitted sample; the linear trend continues).

    Example: varsim(varfit([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 61)], 1), 5, 3)
    """
    a, const, tcoef, sigma, last, total = _check_var(Fit)
    n = _int(NumObs, "NumObs", 1)
    rng = np.random.default_rng(_int(Seed, "Seed", 0))
    chol = np.linalg.cholesky(sigma)
    p = a.shape[0]
    hist = [row for row in last]
    out = []
    for step in range(1, n + 1):
        value = const + tcoef * (total + step) + chol @ rng.standard_normal(len(const))
        for l in range(1, p + 1):
            value = value + a[l - 1] @ hist[-l]
        hist.append(value)
        out.append(value)
    return np.array(out)


def varroots(Fit):
    """Moduli of the eigenvalues of the VAR companion matrix, largest first (all below 1 means stable).

    Example: varroots(varfit([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 61)], 2))
    """
    a, *_ = _check_var(Fit)
    p, k = a.shape[0], a.shape[1]
    companion = np.zeros((k * p, k * p))
    companion[:k] = np.hstack(list(a))
    companion[k:, :-k] = np.eye(k * (p - 1))
    return np.sort(np.abs(np.linalg.eigvals(companion)))[::-1]


def varlrtest(Y, P0, P1, Trend="const"):
    """Likelihood-ratio test of VAR(P0) against VAR(P1), P0 < P1, on the common sample (observations after P1).

    Statistic = T (ln|S0| - ln|S1|) with ML covariances, chi-square with k^2 (P1 - P0) degrees of freedom. Returns a
    dict with Statistic, PValue, DF and Reject (5%).

    Example: varlrtest([[mod(sin(12.9898*k)*43758.5453, 1), mod(sin(78.233*k)*43758.5453, 1)] for k in range(1, 81)], 1, 3)
    """
    y = matrix(Y, "Y", 10, 1)
    p0, p1 = _int(P0, "P0", 0), _int(P1, "P1", 1)
    if p0 >= p1:
        raise ValueError("P0 must be smaller than P1")
    trend = _trend_choice(Trend)
    k = y.shape[1]
    logs = []
    for p in (p0, p1):
        if p == 0:
            rows = np.arange(p1, len(y))
            det = _deterministics(trend, rows + 1)
            target = y[rows]
            resid = target - det @ np.linalg.lstsq(det, target, rcond=None)[0] if det.shape[1] else target
        else:
            resid = _var_estimate(y, p, trend, start=p1)[1]
        logs.append(np.linalg.slogdet(resid.T @ resid / len(resid))[1])
    stat = len(y[p1:]) * (logs[0] - logs[1])
    df = k * k * (p1 - p0)
    pvalue = float(stats.chi2.sf(stat, df))
    return {"Statistic": float(stat), "PValue": pvalue, "DF": df, "Reject": bool(pvalue < 0.05)}


# Asymptotic 1%/5%/10% critical values of the residual-based unit-root test (N = number of variables).
_EG_CV = {
    "const": {2: (-3.90, -3.34, -3.04), 3: (-4.29, -3.74, -3.45), 4: (-4.64, -4.10, -3.81), 5: (-4.96, -4.42, -4.13),
              6: (-5.25, -4.71, -4.42)},
    "trend": {2: (-4.32, -3.78, -3.50), 3: (-4.66, -4.12, -3.84), 4: (-4.97, -4.43, -4.15), 5: (-5.28, -4.72, -4.43)},
}


def egtest(y, X, Trend="const", Lags=0):
    """Engle-Granger two-step cointegration test: regress y on X (and a constant or constant + trend), then test the
    residual for a unit root with an augmented Dickey-Fuller regression (no deterministics, Lags lagged differences).

    Critical values (1%, 5%, 10%) are approximate asymptotic values for 2-6 variables ('const') or 2-5 ('trend');
    Reject is True when the statistic is below the 5% value. Returns a dict with Statistic, CriticalValues, Reject,
    Beta (regression coefficients), Residuals and Rho.

    Example: egtest(cumsum([mod(sin(12.9898*k)*43758.5453, 1) - 0.5 for k in range(1, 101)]) * 2 + [0.3*mod(sin(78.233*k)*43758.5453, 1) for k in range(1, 101)], cumsum([mod(sin(12.9898*k)*43758.5453, 1) - 0.5 for k in range(1, 101)]))
    """
    yv = vector(y, "y", 15)
    x = matrix(X, "X")
    if x.shape[0] != len(yv):
        raise ValueError("X needs one row per observation of y")
    trend = choice(Trend, ("const", "trend"), "Trend")
    lags = _int(Lags, "Lags", 0)
    nvar = 1 + x.shape[1]
    if nvar not in _EG_CV[trend]:
        raise ValueError("Critical values are available for 2 to 6 variables ('const') or 2 to 5 ('trend')")
    det = _deterministics(trend, np.arange(1, len(yv) + 1))
    design = np.column_stack((det, x))
    beta, _, u, _, _ = _ols(design, yv)
    du = np.diff(u)
    rows = np.arange(lags, len(du))
    cols = [u[rows]] + [du[rows - j] for j in range(1, lags + 1)]
    coef, se, _, _, _ = _ols(np.column_stack(cols), du[rows])
    stat = float(coef[0] / se[0])
    cv = np.array(_EG_CV[trend][nvar])
    return {"Statistic": stat, "CriticalValues": cv, "Reject": bool(stat < cv[1]), "Beta": beta, "Residuals": u,
            "Rho": float(coef[0])}


# Asymptotic 5% critical values for the unrestricted-constant case, indexed by (number of variables - rank) 1..5.
_JO_TRACE_5 = np.array([4.1296, 12.3212, 24.2761, 40.1749, 60.0627])
_JO_MAXEIG_5 = np.array([4.1296, 11.2246, 17.7961, 24.1592, 30.4428])


def johansentest(Y, P=2):
    """Johansen cointegration rank test for 2-5 series, VAR(P) in levels with an unrestricted constant (P >= 2).

    Row i of the statistics tests rank <= i against more. Returns a dict with Eigenvalues, TraceStat, MaxEigStat,
    TraceCrit and MaxEigCrit (approximate asymptotic 5% values), Rank (sequential trace test at 5%) and Beta
    (cointegrating vectors as columns, normalized so that V' S11 V = I).

    Example: x = cumsum([mod(sin(12.9898*k)*43758.5453, 1) - 0.5 for k in range(1, 121)]); johansentest([[a, 2*a + mod(sin(78.233*k)*43758.5453, 1)] for a, k in zip(x, range(1, 121))], 2)
    """
    y = matrix(Y, "Y", 20, 2)
    p = _int(P, "P", 2)
    t_total, k = y.shape
    if k > 5:
        raise ValueError("Y may have at most 5 columns")
    rows = np.arange(p, t_total)
    dy = y[rows] - y[rows - 1]
    level = y[rows - 1]
    z = np.column_stack([y[rows - i] - y[rows - i - 1] for i in range(1, p)] + [np.ones(len(rows))])
    r0 = dy - z @ np.linalg.lstsq(z, dy, rcond=None)[0]
    r1 = level - z @ np.linalg.lstsq(z, level, rcond=None)[0]
    n = len(rows)
    s00, s11, s01 = r0.T @ r0 / n, r1.T @ r1 / n, r0.T @ r1 / n
    matrix_a = s01.T @ np.linalg.solve(s00, s01)
    values, vectors = linalg.eigh(matrix_a, s11)
    order = np.argsort(values)[::-1]
    lam = np.clip(values[order], 0.0, 1 - 1e-12)
    vectors = vectors[:, order]
    log_terms = np.log1p(-lam)
    trace = -n * np.cumsum(log_terms[::-1])[::-1]
    maxeig = -n * log_terms
    trace_crit = _JO_TRACE_5[:k][::-1]
    maxeig_crit = _JO_MAXEIG_5[:k][::-1]
    rank = 0
    while rank < k and trace[rank] > trace_crit[rank]:
        rank += 1
    return {"Eigenvalues": lam, "TraceStat": trace, "MaxEigStat": maxeig, "TraceCrit": trace_crit,
            "MaxEigCrit": maxeig_crit, "Rank": rank, "Beta": vectors}


def ecmfit(y, X, Lags=0):
    """Engle-Granger error-correction model by two-step least squares.

    Step 1: y = c + X b + u. Step 2: dy_t = a0 + Adjustment u_(t-1) + dX_t G0 + sum_(i<=Lags) (phi_i dy_(t-i) +
    dX_(t-i) G_i). Returns a dict with CointVector [c, b], Adjustment (speed of correction, negative when stable),
    AdjustmentTStat, ShortRun (all step-2 coefficients: constant, Adjustment, then the short-run terms),
    ShortRunStdErr, Residuals and R2.

    Example: ecmfit(cumsum([mod(sin(12.9898*k)*43758.5453, 1) - 0.5 for k in range(1, 101)]) * 2 + [0.3*mod(sin(78.233*k)*43758.5453, 1) for k in range(1, 101)], cumsum([mod(sin(12.9898*k)*43758.5453, 1) - 0.5 for k in range(1, 101)]), 1)
    """
    yv = vector(y, "y", 15)
    x = matrix(X, "X")
    if x.shape[0] != len(yv):
        raise ValueError("X needs one row per observation of y")
    lags = _int(Lags, "Lags", 0)
    design = np.column_stack((np.ones(len(yv)), x))
    cointegrating, _, u, _, _ = _ols(design, yv)
    dy, dx = np.diff(yv), np.diff(x, axis=0)
    rows = np.arange(lags, len(dy))
    cols = [np.ones(len(rows)), u[rows]] + [dx[rows]]
    for i in range(1, lags + 1):
        cols += [dy[rows - i][:, None], dx[rows - i]]
    cols = [c if c.ndim == 2 else c[:, None] for c in cols]
    full = np.hstack(cols)
    target = dy[rows]
    coef, se, resid, _, _ = _ols(full, target)
    r2 = 1 - float(resid @ resid) / float(np.sum((target - target.mean()) ** 2))
    return {"CointVector": cointegrating, "Adjustment": float(coef[1]), "AdjustmentTStat": float(coef[1] / se[1]),
            "ShortRun": coef, "ShortRunStdErr": se, "Residuals": resid, "R2": r2}


# ==== Category 3: univariate time series ===========================================================
def _autocov(y, nlags):
    d = y - y.mean()
    n = len(d)
    return np.array([float(d[:n - j] @ d[j:]) / n for j in range(nlags + 1)])


def yulewalker(y, P):
    """Autoregression of order P from the Yule-Walker equations (biased sample autocovariances).

    Returns a dict with AR (coefficients phi_1..phi_P), Sigma2 (innovation variance), Mean and Last (final P
    observations, for arforecast).

    Example: yulewalker([0.2, 0.5, 0.1, -0.3, -0.1, 0.4, 0.6, 0.2, -0.2, -0.5, -0.1, 0.3, 0.5, 0.1], 2)
    """
    v = vector(y, "y", 5)
    p = _int(P, "P", 1)
    if p >= len(v):
        raise ValueError("P must be smaller than the series length")
    g = _autocov(v, p)
    if g[0] <= 0:
        raise ValueError("The series must not be constant")
    phi = linalg.solve_toeplitz(g[:p], g[1:p + 1])
    return {"AR": phi, "Sigma2": float(g[0] - phi @ g[1:p + 1]), "Mean": float(v.mean()), "Last": v[-p:]}


def aroptorder(y, MaxP, Criterion="aic"):
    """Autoregressive order selection by Yule-Walker fits of order 0..MaxP; Criterion 'aic' or 'bic'.

    The criterion is ln(sigma2_p) + penalty p / n with penalty 2 (aic) or ln n (bic). Returns a dict with Order and
    Criteria (for orders 0..MaxP).

    Example: aroptorder([0.2, 0.5, 0.1, -0.3, -0.1, 0.4, 0.6, 0.2, -0.2, -0.5, -0.1, 0.3, 0.5, 0.1, -0.2, 0.3], 3, "bic")
    """
    v = vector(y, "y", 8)
    max_p = _int(MaxP, "MaxP", 1)
    if max_p >= len(v) // 2:
        raise ValueError("MaxP is too large for the series length")
    crit = choice(Criterion, ("aic", "bic"), "Criterion")
    n = len(v)
    penalty = 2.0 if crit == "aic" else math.log(n)
    g = _autocov(v, max_p)
    values = [math.log(g[0])]
    for p in range(1, max_p + 1):
        phi = linalg.solve_toeplitz(g[:p], g[1:p + 1])
        sigma2 = g[0] - phi @ g[1:p + 1]
        if sigma2 <= 0:
            raise ValueError("The autocovariances are not positive definite")
        values.append(math.log(sigma2) + penalty * p / n)
    return {"Order": int(np.argmin(values)), "Criteria": np.array(values)}


def arforecast(Fit, Horizon):
    """Forecasts for horizons 1..Horizon from a yulewalker dict (mean-reverting recursion).

    Example: arforecast(yulewalker([0.2, 0.5, 0.1, -0.3, -0.1, 0.4, 0.6, 0.2, -0.2, -0.5, -0.1, 0.3, 0.5, 0.1], 2), 5)
    """
    phi = vector(_dict_field(Fit, "AR", "yulewalker"), "AR")
    mean = scalar(_dict_field(Fit, "Mean", "yulewalker"), "Mean")
    hist = list(vector(_dict_field(Fit, "Last", "yulewalker"), "Last") - mean)
    out = []
    for _ in range(_int(Horizon, "Horizon", 1)):
        value = sum(phi[i] * hist[-1 - i] for i in range(len(phi)))
        hist.append(value)
        out.append(value + mean)
    return np.array(out)


def _llm_filter(y, s2eps, s2eta, p0):
    n = len(y)
    pred, ppred, filt, pfilt = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    v, f = np.empty(n), np.empty(n)
    a, p = y[0], p0
    for t in range(n):
        pred[t], ppred[t] = a, p
        v[t] = y[t] - a
        f[t] = p + s2eps
        gain = p / f[t]
        filt[t] = a + gain * v[t]
        pfilt[t] = p * s2eps / f[t]
        a, p = filt[t], pfilt[t] + s2eta
    loglik = float(-0.5 * np.sum(math.log(2 * math.pi) + np.log(f[1:]) + v[1:] ** 2 / f[1:]))
    return pred, ppred, filt, pfilt, v, f, loglik


def _variances(s2eps, s2eta):
    a, b = scalar(s2eps, "SigmaEps2"), scalar(s2eta, "SigmaEta2")
    if a <= 0 or b < 0:
        raise ValueError("SigmaEps2 must be positive and SigmaEta2 nonnegative")
    return a, b


def locallevelfilter(y, SigmaEps2, SigmaEta2, P0=1e7):
    """Kalman filter for the local-level model y_t = mu_t + e_t, mu_(t+1) = mu_t + eta_t (variances SigmaEps2, SigmaEta2).

    The state starts at y[0] with variance P0 (a near-diffuse start); the log-likelihood excludes the first
    observation. Returns a dict with Level and Variance (filtered), Predicted and PredictedVariance (one step ahead),
    Innovations, InnovationVar and LogLikelihood.

    Example: locallevelfilter([1.0, 1.2, 0.9, 1.4, 1.6, 1.5, 1.9], 0.05, 0.02)
    """
    v = vector(y, "y", 3)
    a, b = _variances(SigmaEps2, SigmaEta2)
    p0 = scalar(P0, "P0")
    if p0 <= 0:
        raise ValueError("P0 must be positive")
    pred, ppred, filt, pfilt, innov, f, ll = _llm_filter(v, a, b, p0)
    return {"Level": filt, "Variance": pfilt, "Predicted": pred, "PredictedVariance": ppred, "Innovations": innov,
            "InnovationVar": f, "LogLikelihood": ll}


def locallevelsmooth(y, SigmaEps2, SigmaEta2, P0=1e7):
    """Fixed-interval smoothed level (Rauch-Tung-Striebel) and its variance for the local-level model.

    Returns (Level, Variance) using all observations at every date.

    Example: locallevelsmooth([1.0, 1.2, 0.9, 1.4, 1.6, 1.5, 1.9], 0.05, 0.02)
    """
    v = vector(y, "y", 3)
    a, b = _variances(SigmaEps2, SigmaEta2)
    pred, ppred, filt, pfilt, *_ = _llm_filter(v, a, b, scalar(P0, "P0"))
    n = len(v)
    sm, sv = filt.copy(), pfilt.copy()
    for t in range(n - 2, -1, -1):
        pnext = pfilt[t] + b
        gain = pfilt[t] / pnext
        sm[t] = filt[t] + gain * (sm[t + 1] - filt[t])
        sv[t] = pfilt[t] + gain ** 2 * (sv[t + 1] - pnext)
    return sm, sv


def locallevelfit(y):
    """Maximum-likelihood estimates of the local-level variances (SigmaEps2, SigmaEta2).

    Returns a dict with SigmaEps2, SigmaEta2, SignalToNoise (their ratio), LogLikelihood and Level (smoothed).

    Example: locallevelfit([1.0, 1.2, 0.9, 1.4, 1.6, 1.5, 1.9, 2.1, 1.8, 2.3, 2.6, 2.4])
    """
    v = vector(y, "y", 8)
    scale = float(np.var(np.diff(v))) or 1.0

    def negll(x):
        return -_llm_filter(v, math.exp(x[0]) * scale, math.exp(x[1]) * scale, 1e7)[-1]

    best = None
    for start in ((0.0, -1.0), (-2.0, 0.0), (0.0, -4.0)):
        res = optimize.minimize(negll, start, method="L-BFGS-B", bounds=[(-25, 10), (-25, 10)])
        if best is None or res.fun < best.fun:
            best = res
    a, b = math.exp(best.x[0]) * scale, math.exp(best.x[1]) * scale
    level = locallevelsmooth(v, a, b)[0]
    return {"SigmaEps2": a, "SigmaEta2": b, "SignalToNoise": b / a, "LogLikelihood": float(-best.fun), "Level": level}


def locallineartrend(y, SigmaEps2, SigmaEta2, SigmaZeta2, P0=1e7):
    """Kalman filter for the local linear trend: y_t = mu_t + e_t, mu_(t+1) = mu_t + beta_t + eta_t, beta_(t+1) = beta_t + zeta_t.

    The state starts at (y[0], 0) with covariance P0 * I; the log-likelihood excludes the first two observations.
    Returns a dict with Level, Slope (filtered) and LogLikelihood.

    Example: locallineartrend([1.0, 1.4, 1.9, 2.5, 2.9, 3.6, 4.0, 4.4], 0.05, 0.01, 0.001)
    """
    v = vector(y, "y", 4)
    a, b = _variances(SigmaEps2, SigmaEta2)
    c = scalar(SigmaZeta2, "SigmaZeta2")
    if c < 0:
        raise ValueError("SigmaZeta2 must be nonnegative")
    p0 = scalar(P0, "P0")
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    state_noise = np.diag([b, c])
    x = np.array([v[0], 0.0])
    cov = np.eye(2) * p0
    level, slope = np.empty(len(v)), np.empty(len(v))
    ll = 0.0
    for t in range(len(v)):
        f = cov[0, 0] + a
        innov = v[t] - x[0]
        gain = cov[:, 0] / f
        x = x + gain * innov
        cov = cov - np.outer(gain, cov[0])
        level[t], slope[t] = x
        if t >= 2:
            ll += -0.5 * (math.log(2 * math.pi) + math.log(f) + innov * innov / f)
        x = transition @ x
        cov = transition @ cov @ transition.T + state_noise
    return {"Level": level, "Slope": slope, "LogLikelihood": float(ll)}


def hamiltonfilter(y, H=8, P=4):
    """Regression-based trend/cycle decomposition: regress y_(t+H) on a constant and y_t..y_(t-P+1).

    Returns (Trend, Cycle), the fitted values and residuals, for the n - H - P + 1 dates that have all regressors; the
    first element belongs to observation index H + P (1-based).

    Example: hamiltonfilter([float(k) + 3*sin(0.5*k) for k in range(1, 41)], 4, 2)
    """
    v = vector(y, "y", 10)
    h, p = _int(H, "H", 1), _int(P, "P", 1)
    rows = np.arange(p - 1, len(v) - h)
    if len(rows) <= p + 1:
        raise ValueError("The series is too short for these H and P")
    design = np.column_stack([np.ones(len(rows))] + [v[rows - j] for j in range(p)])
    target = v[rows + h]
    beta = np.linalg.lstsq(design, target, rcond=None)[0]
    fitted = design @ beta
    return fitted, target - fitted


def seasonaldecomp(y, Period, Model="additive"):
    """Classical seasonal decomposition with a centered moving-average trend (Model 'additive' or 'multiplicative').

    Returns a dict with Seasonal (Period factors in calendar phase order starting at observation 1, zero-sum or
    mean-one), Trend and Residual (valid middle section only) and Start (0-based index of the first valid
    observation).

    Example: seasonaldecomp([10 + 0.5*k + [3, -1, -2, 0][k % 4] for k in range(24)], 4)
    """
    v = vector(y, "y", 4)
    m = _int(Period, "Period", 2)
    model = choice(Model, ("additive", "multiplicative"), "Model")
    if len(v) < 2 * m:
        raise ValueError("At least two full periods are required")
    if model == "multiplicative" and np.any(v <= 0):
        raise ValueError("y must be positive for the multiplicative model")
    if m % 2:
        w = np.ones(m) / m
    else:
        w = np.concatenate(([0.5], np.ones(m - 1), [0.5])) / m
    trend = np.convolve(v, w, mode="valid")
    start = (len(w) - 1) // 2
    seg = v[start:start + len(trend)]
    detrended = seg - trend if model == "additive" else seg / trend
    phase = (np.arange(len(trend)) + start) % m
    raw = np.array([detrended[phase == j].mean() for j in range(m)])
    seasonal = raw - raw.mean() if model == "additive" else raw / raw.mean()
    adjusted = seasonal[phase]
    residual = seg - trend - adjusted if model == "additive" else seg / (trend * adjusted)
    return {"Seasonal": seasonal, "Trend": trend, "Residual": residual, "Start": start}


def longrunvar(x, Lags=None):
    """Long-run variance with Bartlett (Newey-West) weights: g0 + 2 sum_(j<=L) (1 - j/(L+1)) g_j.

    Lags defaults to floor(4 (n/100)^(2/9)); autocovariances divide by n.

    Example: longrunvar([0.2, 0.5, 0.1, -0.3, -0.1, 0.4, 0.6, 0.2, -0.2, -0.5, -0.1, 0.3], 2)
    """
    v = vector(x, "x", 3)
    n = len(v)
    lags = int(4 * (n / 100) ** (2 / 9)) if Lags is None else _int(Lags, "Lags", 0)
    if lags >= n:
        raise ValueError("Lags must be smaller than the series length")
    g = _autocov(v, lags)
    return float(g[0] + 2 * sum((1 - j / (lags + 1)) * g[j] for j in range(1, lags + 1)))


def oufit(y, Dt=1.0):
    """Mean-reversion (Ornstein-Uhlenbeck) parameters from the exact discretization y_(t+1) = a + b y_t + e.

    Returns a dict with Kappa = -ln(b)/Dt, Theta = a/(1-b), Sigma, HalfLife = ln 2/Kappa and the slope B; requires
    0 < b < 1.

    Example: oufit([1.0, 0.8, 0.95, 0.6, 0.7, 0.5, 0.65, 0.4, 0.5, 0.45, 0.3, 0.42], 1 / 252)
    """
    v = vector(y, "y", 5)
    dt = scalar(Dt, "Dt")
    if dt <= 0:
        raise ValueError("Dt must be positive")
    (a, b), _, resid, s2, _ = _ols(np.column_stack((np.ones(len(v) - 1), v[:-1])), v[1:])
    if not 0 < b < 1:
        raise ValueError("The fitted autoregressive slope must lie in (0, 1) for mean reversion")
    kappa = -math.log(b) / dt
    return {"Kappa": kappa, "Theta": float(a / (1 - b)), "Sigma": float(math.sqrt(s2 * 2 * kappa / (1 - b * b))),
            "HalfLife": math.log(2) / kappa, "B": float(b)}


def hurstexp(x):
    """Hurst exponent of an increment series by rescaled-range analysis over dyadic block sizes (at least 32 values).

    The slope of ln(R/S) against ln(block size) for block sizes 8, 16, ... up to n/2; about 0.5 for independent data.

    Example: hurstexp([mod(sin(12.9898*k)*43758.5453, 1) - 0.5 for k in range(1, 129)])
    """
    v = vector(x, "x", 32)
    sizes, values = [], []
    size = 8
    while size <= len(v) // 2:
        ratios = []
        for i in range(len(v) // size):
            block = v[i * size:(i + 1) * size]
            dev = np.cumsum(block - block.mean())
            spread = dev.max() - dev.min()
            sd = block.std()
            if sd > 0:
                ratios.append(spread / sd)
        if ratios:
            sizes.append(size)
            values.append(np.mean(ratios))
        size *= 2
    if len(sizes) < 2:
        raise ValueError("The series has too little variation for rescaled-range analysis")
    return float(np.polyfit(np.log(sizes), np.log(values), 1)[0])


def _regression_input(y, X):
    yv = vector(y, "y", 8)
    x = matrix(X, "X")
    if x.shape[0] != len(yv):
        raise ValueError("X needs one row per observation of y")
    design = np.column_stack((np.ones(len(yv)), x))
    return yv, x, design, _ols(design, yv)[2]


def bptest(y, X):
    """Breusch-Pagan heteroskedasticity test (Koenker's studentized form) for the regression of y on X plus a constant.

    The statistic is n R^2 from regressing squared residuals on [1, X]; chi-square with columns(X) degrees of freedom.
    Returns a dict with Statistic, PValue, DF and Reject (5%).

    Example: bptest([1.2, 2.1, 2.8, 4.5, 4.9, 6.8, 6.9, 9.5, 8.7, 12.0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    """
    _, x, design, resid = _regression_input(y, X)
    target = resid ** 2
    _, _, r2res, _, _ = _ols(design, target)
    r2 = 1 - float(r2res @ r2res) / float(np.sum((target - target.mean()) ** 2))
    stat = len(resid) * r2
    df = x.shape[1]
    p = float(stats.chi2.sf(stat, df))
    return {"Statistic": stat, "PValue": p, "DF": df, "Reject": bool(p < 0.05)}


def bgtest(y, X, Lags=1):
    """Breusch-Godfrey serial-correlation test of order Lags for the regression of y on X plus a constant.

    The statistic is n R^2 from regressing the residuals on [1, X, lagged residuals (pre-sample zeros)]; chi-square
    with Lags degrees of freedom. Returns a dict with Statistic, PValue, DF and Reject (5%).

    Example: bgtest([1.2, 2.1, 2.8, 4.5, 4.9, 6.8, 6.9, 9.5, 8.7, 12.0, 11.1, 13.4], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 2)
    """
    _, _, design, resid = _regression_input(y, X)
    lags = _int(Lags, "Lags", 1)
    n = len(resid)
    lagged = np.column_stack([np.concatenate((np.zeros(j), resid[:n - j])) for j in range(1, lags + 1)])
    _, _, aux, _, _ = _ols(np.column_stack((design, lagged)), resid)
    r2 = 1 - float(aux @ aux) / float(resid @ resid)
    stat = n * r2
    p = float(stats.chi2.sf(stat, lags))
    return {"Statistic": stat, "PValue": p, "DF": lags, "Reject": bool(p < 0.05)}


def rollingcorr(X, Y, Window):
    """Rolling Pearson correlation of two series over Window observations; length n - Window + 1.

    Example: rollingcorr([1, 2, 3, 5, 4, 6, 8], [2, 1, 4, 4, 6, 5, 9], 4)
    """
    x, y = vector(X, "X", 3), vector(Y, "Y", 3)
    _same_length(x, y)

    def corr(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            raise ValueError("A window contains a constant series; the correlation is undefined")
        return float(np.corrcoef(a, b)[0, 1])

    return _rolling(corr, _int(Window, "Window", 3), x, y)


def rollingbeta(Y, X, Window):
    """Rolling regression slope (beta) of Y on X, cov(X,Y)/var(X), over Window observations; length n - Window + 1.

    Example: rollingbeta([0.02, -0.01, 0.03, 0.01, -0.02, 0.04], [0.01, -0.005, 0.02, 0.0, -0.01, 0.025], 4)
    """
    y, x = vector(Y, "Y", 3), vector(X, "X", 3)
    _same_length(x, y)

    def beta(a, b):
        var = float(np.var(b))
        if var == 0:
            raise ValueError("A window contains a constant X; the slope is undefined")
        return float(np.mean((a - a.mean()) * (b - b.mean())) / var)

    return _rolling(beta, _int(Window, "Window", 3), y, x)


def excessret(Returns, RiskFree=0.0):
    """Excess returns: Returns minus RiskFree (a scalar, or one value per period).

    Example: excessret([[0.01, 0.02], [-0.01, 0.03], [0.02, 0.0]], [0.001, 0.001, 0.002])
    """
    r = real(Returns, "Returns")
    rf = real(RiskFree, "RiskFree")
    if rf.size == 1:
        return shaped(r - rf.reshape(-1)[0])
    if r.ndim == 0 or rf.ndim != 1 or r.shape[0] != rf.size:
        raise ValueError("RiskFree must be a scalar or have one value per row of Returns")
    return r - rf.reshape((-1,) + (1,) * (r.ndim - 1))


def annualret(Returns, PeriodsPerYear=252):
    """Geometric annualized return per column: prod(1 + r)^(PeriodsPerYear / n) - 1.

    Example: annualret([0.01, -0.005, 0.007, 0.002, -0.001], 252)
    """
    r = matrix(Returns, "Returns")
    per = scalar(PeriodsPerYear, "PeriodsPerYear")
    if per <= 0:
        raise ValueError("PeriodsPerYear must be positive")
    if np.any(r <= -1):
        raise ValueError("Returns must exceed -1")
    out = np.exp(per / len(r) * np.sum(np.log1p(r), axis=0)) - 1
    return float(out[0]) if out.size == 1 else out


# ---- catalog ------------------------------------------------------------------------------------
def numeric_econ_m39():
    return {
        "Financial Econometrics: Volatility Models and Estimators (M39)": (
            garchfit, gjrfit, egarchfit, garchsim, garchforecast, ewmavol, ewmacov, volhalflife, signbiastest,
            parkinsonvol, garmanklassvol, rogerssatchellvol, yangzhangvol, realizedvar, bipowervar, semivariance,
            jumptest, rollingvol),
        "Financial Econometrics: Vector Autoregression and Cointegration (M39)": (
            varfit, varselect, varforecast, varirf, varfevd, varsim, varroots, varlrtest, egtest, johansentest, ecmfit),
        "Financial Econometrics: Autoregression, State-Space Trends, Filters and Diagnostics (M39)": (
            yulewalker, aroptorder, arforecast, locallevelfilter, locallevelsmooth, locallevelfit, locallineartrend,
            hamiltonfilter, seasonaldecomp, longrunvar, oufit, hurstexp, bptest, bgtest, rollingcorr, rollingbeta,
            excessret, annualret),
    }
