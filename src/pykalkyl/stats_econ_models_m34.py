"""M34 time-series model objects (dicts): ARIMA, conditional-variance models, VAR, Bayesian linear regression."""

import math

import numpy as np
from scipy import optimize, signal, stats

from .econometric_dynamics import armafevd, armairf
from .stats_util_m34 import alpha_value, hessian, jsonable, mat, num, pinv_cov, scalar, vec

_EZ = math.sqrt(2.0 / math.pi)


def _opt_vec(value, label):
    return None if value is None else [float(v) for v in vec(value, label, 0)]


def _count(value, label):
    return scalar(value, label, integer=True, nonnegative=True)


# ------------------------------------------------------------------ constructors

def arima(*orders, AR=None, MA=None, D=None, Constant=None, Variance=None):
    """Create an ARIMA(p, d, q) model object (a dict) with optional fixed coefficients.

    Call arima(p, d, q) for an all-unknown model, or give AR (list of autoregressive coefficients), MA, D, Constant and Variance by keyword; anything left out stays unknown (None) and is estimated by estimate. The model is w_t = Constant + sum AR_i w_{t-i} + e_t + sum MA_j e_{t-j} with w the D-times differenced series and Gaussian innovations of the given Variance. Only non-seasonal terms are supported.

    Example: arima(1, 1, 1)
    """
    if orders and len(orders) != 3:
        raise ValueError("Give the three orders p, d, q or none")
    if orders and (AR is not None or MA is not None or D is not None):
        raise ValueError("Use either orders or AR/MA/D keywords")
    p, d, q = (0, 0, 0) if not orders else (_count(o, "order") for o in orders)
    ar, ma = _opt_vec(AR, "AR"), _opt_vec(MA, "MA")
    if orders:
        ar, ma = [None] * p, [None] * q
    else:
        ar = ar or []
        ma = ma or []
        d = 0 if D is None else _count(D, "D")
    if Variance is not None and scalar(Variance, "Variance") <= 0:
        raise ValueError("Variance must be positive")
    return jsonable({"Type": "arima", "P": len(ar), "D": d, "Q": len(ma), "AR": ar, "MA": ma,
                     "Constant": None if Constant is None else scalar(Constant, "Constant"),
                     "Variance": None if Variance is None else float(Variance)})


def _coef_list(value, label):
    """Coefficient list in which None marks an unknown entry."""
    if value is None:
        return None
    items = list(np.asarray(value, dtype=object).ravel())
    return [None if v is None else float(vec(v, label)[0]) for v in items]


def _cv_model(kind, P, Q, Constant, GARCH, ARCH, Leverage):
    if kind == "garch":
        Leverage = None
    g, a, x = (_coef_list(v, label) for v, label in ((GARCH, "GARCH"), (ARCH, "ARCH"), (Leverage, "Leverage")))
    p = len(g) if g is not None else _count(P, "P")
    q = len(a) if a is not None else _count(Q, "Q")
    if g is not None and P is not None and p != int(P) or a is not None and Q is not None and q != int(Q):
        raise ValueError("GARCH/ARCH lengths disagree with P/Q")
    if x is not None and len(x) != q:
        raise ValueError("Leverage must have as many entries as ARCH")
    if p == 0 and q == 0:
        raise ValueError("At least one GARCH or ARCH lag is required")
    return jsonable({
        "Type": kind, "P": p, "Q": q, "Constant": None if Constant is None else scalar(Constant, "Constant"),
        "GARCH": g if g is not None else [None] * p, "ARCH": a if a is not None else [None] * q,
        "Leverage": None if kind == "garch" else (x if x is not None else [None] * q),
    })


def garch(P=None, Q=None, *, Constant=None, GARCH=None, ARCH=None):
    """Create a GARCH(P, Q) conditional-variance model object (a dict).

    sigma2_t = Constant + sum GARCH_i sigma2_{t-i} + sum ARCH_j e_{t-j}^2 for a zero-mean innovation series e. P counts the GARCH lags and Q the ARCH lags (or give the coefficient lists by keyword). Unspecified values are None and are estimated by estimate.

    Example: garch(1, 1)
    """
    return _cv_model("garch", P, Q, Constant, GARCH, ARCH, None)


def gjr(P=None, Q=None, *, Constant=None, GARCH=None, ARCH=None, Leverage=None):
    """Create a GJR conditional-variance model object (a dict) with an extra term for negative shocks.

    sigma2_t = Constant + sum GARCH_i sigma2_{t-i} + sum ARCH_j e_{t-j}^2 + sum Leverage_j * 1[e_{t-j}<0] * e_{t-j}^2. P and Q give the lag counts, or pass the coefficient lists by keyword; unspecified values are None.

    Example: gjr(1, 1)
    """
    return _cv_model("gjr", P, Q, Constant, GARCH, ARCH, Leverage)


def egarch(P=None, Q=None, *, Constant=None, GARCH=None, ARCH=None, Leverage=None):
    """Create an exponential GARCH model object (a dict) for the logarithm of the conditional variance.

    log sigma2_t = Constant + sum GARCH_i log sigma2_{t-i} + sum ARCH_j (|z_{t-j}| - sqrt(2/pi)) + sum Leverage_j z_{t-j} with standardized innovations z = e/sigma. P and Q give the lag counts, or pass the coefficient lists by keyword; unspecified values are None.

    Example: egarch(1, 1)
    """
    return _cv_model("egarch", P, Q, Constant, GARCH, ARCH, Leverage)


def varm(*orders, AR=None, Constant=None, Covariance=None):
    """Create a vector autoregression object (a dict): y_t = Constant + sum AR_k y_{t-k} + innovation.

    Call varm(n, p) for n series and p lags with unknown coefficients, or pass AR as a list of p square matrices (and optionally Constant and the innovation Covariance). Unknown entries are None and are estimated by estimate.

    Example: varm(AR=[[[0.5, 0.1], [0.0, 0.4]]], Covariance=[[1.0, 0.2], [0.2, 0.5]])
    """
    if AR is not None:
        if orders:
            raise ValueError("Use either (n, p) or AR")
        a = num(AR, "AR")
        if a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or a.shape[1] != a.shape[2]:
            raise ValueError("AR must be a list of equally sized square matrices")
        n, p = a.shape[1], a.shape[0]
        ar = a.tolist()
    else:
        if len(orders) != 2:
            raise ValueError("Give (n, p) or the AR matrices")
        n, p = scalar(orders[0], "n", integer=True, positive=True), _count(orders[1], "p")
        ar = [[[None] * n for _ in range(n)] for _ in range(p)]
    const = None if Constant is None else vec(Constant, "Constant").tolist()
    if const is not None and len(const) != n:
        raise ValueError("Constant must have one entry per series")
    cov = None
    if Covariance is not None:
        c = mat(Covariance, "Covariance")
        if c.shape != (n, n) or not np.allclose(c, c.T) or np.min(np.linalg.eigvalsh(c)) <= 0:
            raise ValueError("Covariance must be a symmetric positive definite n-by-n matrix")
        cov = c.tolist()
    return jsonable({"Type": "varm", "NumSeries": n, "P": p, "AR": ar, "Constant": const, "Covariance": cov})


# ------------------------------------------------------------------ ARIMA estimation

def _check_series(y):
    v = vec(y, "y", 3)
    if not np.all(np.isfinite(v)):
        raise ValueError("y must be finite")
    return v


def _arima_parts(model):
    d = int(model["D"])
    return d, [None if v is None else float(v) for v in model["AR"]], [None if v is None else float(v) for v in model["MA"]]


def _arima_resid(w, c, ar, ma):
    p = len(ar)
    u = np.zeros(w.size)
    if w.size > p:
        pred = np.full(w.size - p, c)
        for i, phi in enumerate(ar):
            pred = pred + phi * w[p - 1 - i: w.size - 1 - i]
        u[p:] = w[p:] - pred
    return signal.lfilter([1.0], [1.0, *ma], u)


def _arima_nll(w, c, ar, ma, var):
    e = _arima_resid(w, c, ar, ma)[len(ar):]
    return 0.5 * e.size * math.log(2 * math.pi * var) + float(e @ e) / (2 * var)


def _estimate_arima(model, y):
    d, ar0, ma0 = _arima_parts(model)
    series = _check_series(y)
    w = np.diff(series, d) if d else series
    p, q = len(ar0), len(ma0)
    if w.size <= p + q + 2:
        raise ValueError("Too few observations for this model")
    const0, var0 = model.get("Constant"), model.get("Variance")
    free = [const0 is None] + [v is None for v in ar0] + [v is None for v in ma0]
    base = np.array([0.0 if const0 is None else const0] + [0.0 if v is None else v for v in ar0] +
                    [0.0 if v is None else v for v in ma0])
    mask = np.array(free)
    if p and mask[1:1 + p].any():
        lagged = np.column_stack([w[p - 1 - i: w.size - 1 - i] for i in range(p)])
        design = np.column_stack((np.ones(w.size - p), lagged)) if mask[0] else lagged
        sol = np.linalg.lstsq(design, w[p:], rcond=None)[0]
        k = 0
        if mask[0]:
            base[0] = sol[0]
            k = 1
        for i in range(p):
            if mask[1 + i]:
                base[1 + i] = sol[k + i]
    elif mask[0]:
        base[0] = w.mean()
    for j in range(q):
        if mask[1 + p + j]:
            base[1 + p + j] = 0.05

    def split(theta):
        full = base.copy()
        full[mask] = theta
        return full[0], list(full[1:1 + p]), list(full[1 + p:])

    def profile(theta):
        c, ar, ma = split(theta)
        e = _arima_resid(w, c, ar, ma)[p:]
        if var0 is not None:
            return 0.5 * e.size * math.log(2 * math.pi * var0) + float(e @ e) / (2 * var0)
        s2 = max(float(e @ e) / e.size, 1e-300)
        return 0.5 * e.size * (math.log(2 * math.pi * s2) + 1)

    theta = base[mask]
    if theta.size:
        theta = optimize.minimize(profile, theta, method="BFGS", options={"gtol": 1e-9}).x
        theta = optimize.minimize(profile, theta, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000}).x
    c, ar, ma = split(theta)
    e = _arima_resid(w, c, ar, ma)[p:]
    var = var0 if var0 is not None else float(e @ e) / e.size
    logl = -_arima_nll(w, c, ar, ma, var)
    names = [n for n, f in zip(["Constant"] + [f"AR{{{i + 1}}}" for i in range(p)] + [f"MA{{{j + 1}}}" for j in range(q)], free) if f]
    full_theta = np.append(theta, var) if var0 is None else theta

    def full_nll(t):
        tt = t[:-1] if var0 is None else t
        v = t[-1] if var0 is None else var
        if v <= 0:
            return 1e300
        cc, aa, mm = split(tt)
        return _arima_nll(w, cc, aa, mm, v)

    cov = pinv_cov(hessian(full_nll, full_theta, rel=1e-4)) if full_theta.size else np.zeros((0, 0))
    est = {**model, "Constant": float(c), "AR": [float(v) for v in ar], "MA": [float(v) for v in ma], "Variance": float(var)}
    est["EstimatedParameters"] = names + (["Variance"] if var0 is None else [])
    return jsonable(est), jsonable(cov), float(logl)


# ------------------------------------------------------------------ conditional variance models

def _cv_arrays(model):
    return (model.get("Constant"), [None if v is None else float(v) for v in model["GARCH"]],
            [None if v is None else float(v) for v in model["ARCH"]],
            None if model.get("Leverage") is None else [None if v is None else float(v) for v in model["Leverage"]])


def _cv_variance(kind, y, kappa, g, a, xi):
    n = y.size
    s0 = float(np.mean(y**2))
    p, q = len(g), len(a)
    if kind == "egarch":
        logv = np.full(n + p, math.log(s0))
        z_abs = np.zeros(n + q)
        z = np.zeros(n + q)
        for t in range(n):
            val = kappa
            for i in range(p):
                val += g[i] * logv[t + p - 1 - i]
            for j in range(q):
                val += a[j] * z_abs[t + q - 1 - j] + xi[j] * z[t + q - 1 - j]
            val = min(max(val, -700.0), 700.0)
            logv[t + p] = val
            zt = y[t] / math.exp(0.5 * val)
            z_abs[t + q] = abs(zt) - _EZ
            z[t + q] = zt
        return np.exp(logv[p:])
    v = np.full(n + p, s0)
    sq = np.full(n + q, s0)
    neg = np.full(n + q, 0.5 * s0)
    for t in range(n):
        val = kappa
        for i in range(p):
            val += g[i] * v[t + p - 1 - i]
        for j in range(q):
            val += a[j] * sq[t + q - 1 - j]
            if xi is not None:
                val += xi[j] * neg[t + q - 1 - j]
        v[t + p] = val
        sq[t + q] = y[t] ** 2
        neg[t + q] = y[t] ** 2 if y[t] < 0 else 0.0
    return v[p:]


def _cv_nll(kind, y, theta, p, q):
    kappa, g, a = theta[0], list(theta[1:1 + p]), list(theta[1 + p:1 + p + q])
    xi = list(theta[1 + p + q:]) if kind != "garch" else None
    v = _cv_variance(kind, y, kappa, g, a, xi)
    if np.any(v <= 0) or not np.all(np.isfinite(v)):
        return 1e300
    return 0.5 * float(np.sum(math.log(2 * math.pi) + np.log(v) + y**2 / v))


def _estimate_cv(model, y):
    kind = model["Type"]
    series = _check_series(y)
    if series.size < 10:
        raise ValueError("At least ten observations are required")
    kappa0, g0, a0, x0 = _cv_arrays(model)
    p, q = len(g0), len(a0)
    fixed = [kappa0] + g0 + a0 + (x0 if x0 is not None else [])
    mask = np.array([v is None for v in fixed])
    s = float(np.std(series))
    if s <= 0:
        raise ValueError("y must not be constant")
    ys = series / s
    gstart = 0.7 / max(p, 1) if p else 0.0
    astart = 0.1 / max(q, 1)
    if kind == "egarch":
        start = [0.0] + [0.5] * p + [0.1] * q + [0.0] * q
    else:
        start = [0.2] + [gstart] * p + [astart] * q + ([0.0] * q if kind == "gjr" else [])
    start = np.array(start, float)
    known = np.array([0.0 if v is None else v for v in fixed])
    # fixed values given on the original scale; move them to the scaled problem
    if kind == "egarch":
        if not mask[0]:
            known[0] = known[0] - (1 - sum(known[1:1 + p])) * 2 * math.log(s)
    elif not mask[0]:
        known[0] = known[0] / s**2
    full0 = np.where(mask, start, known)

    def assemble(t):
        out = known.copy()
        out[mask] = t
        return out

    def objective(t):
        return _cv_nll(kind, ys, assemble(t), p, q)

    t0 = full0[mask]
    if kind == "egarch":
        theta = optimize.minimize(objective, t0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 6000}).x
        theta = optimize.minimize(objective, theta, method="BFGS").x
    else:
        idx = np.where(mask)[0]
        bounds = []
        for i in idx:
            if i == 0:
                bounds.append((1e-8, None))
            elif i < 1 + p + q:
                bounds.append((0.0, None))
            else:
                bounds.append((None, None))

        def persistence(t):
            f = assemble(t)
            total = np.sum(f[1:1 + p]) + np.sum(f[1 + p:1 + p + q])
            if kind == "gjr":
                total += 0.5 * np.sum(f[1 + p + q:])
            return 1 - 1e-6 - total

        cons = [{"type": "ineq", "fun": persistence}]
        if kind == "gjr":
            for j in range(q):
                cons.append({"type": "ineq", "fun": lambda t, j=j: assemble(t)[1 + p + j] + assemble(t)[1 + p + q + j]})
        res = optimize.minimize(objective, t0, method="SLSQP", bounds=bounds, constraints=cons,
                                options={"maxiter": 500, "ftol": 1e-12})
        theta = res.x
    est_s = assemble(theta)
    if kind == "egarch":
        est_s[0] = est_s[0] + (1 - float(np.sum(est_s[1:1 + p]))) * 2 * math.log(s)
    else:
        est_s[0] = est_s[0] * s**2
    nll = _cv_nll(kind, series, est_s, p, q)

    def original(t):
        out = est_s.copy()
        out[mask] = t
        return _cv_nll(kind, series, out, p, q)

    t_orig = est_s[mask]
    cov = pinv_cov(hessian(original, t_orig, rel=1e-4)) if t_orig.size else np.zeros((0, 0))
    est = {**model, "Constant": float(est_s[0]), "GARCH": [float(v) for v in est_s[1:1 + p]],
           "ARCH": [float(v) for v in est_s[1 + p:1 + p + q]]}
    if kind != "garch":
        est["Leverage"] = [float(v) for v in est_s[1 + p + q:]]
    labels = ["Constant"] + [f"GARCH{{{i + 1}}}" for i in range(p)] + [f"ARCH{{{j + 1}}}" for j in range(q)] + \
        ([f"Leverage{{{j + 1}}}" for j in range(q)] if kind != "garch" else [])
    est["EstimatedParameters"] = [n for n, m in zip(labels, mask) if m]
    return jsonable(est), jsonable(cov), -nll


# ------------------------------------------------------------------ VAR estimation

def _var_parts(model):
    n, p = int(model["NumSeries"]), int(model["P"])
    return n, p


def _estimate_var(model, y):
    n, p = _var_parts(model)
    Y = mat(y, "Y", p + 3)
    if Y.shape[1] != n:
        raise ValueError("Y must have one column per series")
    T = Y.shape[0]
    X = np.column_stack([np.ones(T - p)] + [Y[p - k - 1: T - k - 1] for k in range(p)])
    target = Y[p:]
    B = np.linalg.lstsq(X, target, rcond=None)[0]
    E = target - X @ B
    cov = E.T @ E / (T - p)
    sign, logdet = np.linalg.slogdet(cov)
    logl = -0.5 * (T - p) * (n * math.log(2 * math.pi) + logdet + n)
    param_cov = np.kron(cov, np.linalg.inv(X.T @ X))
    est = {**model, "Constant": B[0].tolist(), "AR": [B[1 + k * n: 1 + (k + 1) * n].T.tolist() for k in range(p)],
           "Covariance": cov.tolist()}
    return jsonable(est), jsonable(param_cov), float(logl)


# ------------------------------------------------------------------ Bayesian linear regression

def conjugateblm(NumPredictors, *, Mu=None, V=None, A=3.0, B=1.0, Intercept=True):
    """Create a conjugate Bayesian linear-regression prior (a dict).

    Prior: beta | sigma2 ~ Normal(Mu, sigma2*V) and sigma2 ~ InverseGamma(shape A, scale B). NumPredictors counts the predictors without the intercept; with Intercept true the coefficient vector has NumPredictors+1 entries (intercept first). Mu defaults to zeros and V to 10 times the identity. Use estimate(prior, X, y) to update it.

    Example: conjugateblm(2, Mu=[0, 0, 0], V=[[10, 0, 0], [0, 10, 0], [0, 0, 10]], A=3, B=1)
    """
    k = scalar(NumPredictors, "NumPredictors", integer=True, nonnegative=True) + (1 if Intercept else 0)
    if k == 0:
        raise ValueError("The model needs at least one coefficient")
    mu = np.zeros(k) if Mu is None else vec(Mu, "Mu")
    cov = 10.0 * np.eye(k) if V is None else mat(V, "V")
    if mu.size != k or cov.shape != (k, k) or not np.allclose(cov, cov.T) or np.min(np.linalg.eigvalsh(cov)) <= 0:
        raise ValueError("Mu must have one entry and V one symmetric positive definite row/column per coefficient")
    return jsonable({"Type": "conjugateblm", "NumPredictors": k - (1 if Intercept else 0), "Intercept": bool(Intercept),
                     "Mu": mu, "V": cov, "A": scalar(A, "A", positive=True), "B": scalar(B, "B", positive=True)})


def diffuseblm(NumPredictors, *, A=3.0, B=1.0, Intercept=True):
    """Create a diffuse Bayesian linear-regression prior (a dict): flat prior on beta, inverse-gamma(A, B) on sigma2.

    NumPredictors counts predictors without the intercept. Updating with estimate(prior, X, y) gives beta | sigma2 ~ Normal(OLS, sigma2*inv(X'X)) and sigma2 ~ InverseGamma(A+(n-k)/2, B+RSS/2); the posterior is returned as a conjugate-type object.

    Example: diffuseblm(2, A=3, B=1)
    """
    k = scalar(NumPredictors, "NumPredictors", integer=True, nonnegative=True) + (1 if Intercept else 0)
    if k == 0:
        raise ValueError("The model needs at least one coefficient")
    return jsonable({"Type": "diffuseblm", "NumPredictors": k - (1 if Intercept else 0), "Intercept": bool(Intercept),
                     "A": scalar(A, "A", positive=True), "B": scalar(B, "B", positive=True)})


def _estimate_blm(model, X, y):
    A = mat(X, "X")
    yv = vec(y, "y")
    if A.shape[0] != yv.size:
        raise ValueError("y must have one entry per row of X")
    if A.shape[1] != model["NumPredictors"]:
        raise ValueError("X must have NumPredictors columns")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(yv))):
        raise ValueError("X and y must be finite")
    design = np.column_stack((np.ones(A.shape[0]), A)) if model["Intercept"] else A
    n, k = design.shape
    gram = design.T @ design
    if model["Type"] == "conjugateblm":
        mu0, V0 = np.asarray(model["Mu"], float), np.asarray(model["V"], float)
        prec0 = np.linalg.inv(V0)
        Vn = np.linalg.inv(prec0 + gram)
        mun = Vn @ (prec0 @ mu0 + design.T @ yv)
        an = model["A"] + n / 2
        bn = model["B"] + 0.5 * (yv @ yv + mu0 @ prec0 @ mu0 - mun @ np.linalg.inv(Vn) @ mun)
    else:
        if np.linalg.matrix_rank(design) < k or n <= k:
            raise ValueError("The design must have full column rank and more rows than coefficients")
        Vn = np.linalg.inv(gram)
        mun = Vn @ design.T @ yv
        rss = float(np.sum((yv - design @ mun) ** 2))
        an = model["A"] + (n - k) / 2
        bn = model["B"] + rss / 2
    post = {"Type": "conjugateblm", "NumPredictors": model["NumPredictors"], "Intercept": model["Intercept"],
            "Mu": mun, "V": Vn, "A": an, "B": bn}
    df = 2 * an
    scale = np.sqrt(np.diag(Vn) * bn / an)
    lo, hi = stats.t.ppf([0.025, 0.975], df)
    summary = {
        "BetaMean": mun, "BetaStd": np.sqrt(np.diag(Vn) * bn / (an - 1)) if an > 1 else None,
        "BetaInterval95": np.column_stack((mun + lo * scale, mun + hi * scale)),
        "Sigma2Mean": bn / (an - 1) if an > 1 else None,
        "Sigma2Std": bn / ((an - 1) * math.sqrt(an - 2)) if an > 2 else None,
    }
    return jsonable(post), jsonable(summary)


# ------------------------------------------------------------------ dispatch

_CV = ("garch", "gjr", "egarch")


def _model_type(model):
    if not isinstance(model, dict) or "Type" not in model:
        raise TypeError("model must be a model dict such as one returned by arima, garch, varm or conjugateblm")
    return model["Type"]


def _require_complete(model):
    def has_none(v):
        return v is None or (isinstance(v, list) and any(has_none(i) for i in v))

    keys = {"arima": ("Constant", "AR", "MA", "Variance"), "garch": ("Constant", "GARCH", "ARCH"),
            "gjr": ("Constant", "GARCH", "ARCH", "Leverage"), "egarch": ("Constant", "GARCH", "ARCH", "Leverage")}
    for k in keys[model["Type"]]:
        if has_none(model.get(k)):
            raise ValueError(f"model has unspecified {k}; estimate it first")


def estimate(model, *data):
    """Estimate the unknown parameters of a model object by maximum likelihood (or Bayesian updating).

    estimate(arima_model, y) maximizes the Gaussian likelihood conditional on the first p differenced values (parameters given in the model stay fixed); estimate(garch/gjr/egarch_model, y) maximizes the Gaussian likelihood of the zero-mean series y with pre-sample variance equal to mean(y^2); estimate(varm_model, Y) is least squares. These return (EstMdl, EstParamCov, logL): the filled-in model, the covariance of its estimated parameters (inverse numerical Hessian, listed in EstMdl EstimatedParameters) and the log-likelihood. estimate(conjugateblm_or_diffuseblm, X, y) returns (posterior, summary) with posterior means, standard deviations and 95 percent intervals.

    Example: estimate(arima(1, 0, 0), [0.5, 0.9, 0.2, -0.4, -0.1, 0.6, 0.8, 0.1, -0.5, -0.2, 0.4, 0.7, 0.0, -0.6, -0.3])
    """
    kind = _model_type(model)
    if kind == "arima" and len(data) == 1:
        return _estimate_arima(model, data[0])
    if kind in _CV and len(data) == 1:
        return _estimate_cv(model, data[0])
    if kind == "varm" and len(data) == 1:
        return _estimate_var(model, data[0])
    if kind in ("conjugateblm", "diffuseblm") and len(data) == 2:
        return _estimate_blm(model, *data)
    raise ValueError("Unsupported model type or wrong number of data arguments")


def infer(model, y):
    """Residuals, variances and log-likelihood implied by a fully specified model.

    For an arima model the result is (E, V, logL): innovations (zero before the first usable index D+p), the constant variance repeated for every time point and the conditional log-likelihood over the usable observations. For garch, gjr and egarch models it is (V, logL): the conditional variances (pre-sample variance mean(y^2)) and the Gaussian log-likelihood.

    Example: infer(arima(AR=[0.5], Constant=0.1, Variance=1.0), [0.5, 0.9, 0.2, -0.4, -0.1, 0.6])
    """
    kind = _model_type(model)
    series = _check_series(y)
    if kind == "arima":
        _require_complete(model)
        d, ar, ma = _arima_parts(model)
        w = np.diff(series, d) if d else series
        p = len(ar)
        if w.size <= p:
            raise ValueError("y is too short for this model")
        e = _arima_resid(w, float(model["Constant"]), ar, ma)
        full = np.concatenate((np.zeros(d), e))
        var = float(model["Variance"])
        logl = -_arima_nll(w, float(model["Constant"]), ar, ma, var)
        return full, np.full(series.size, var), logl
    if kind in _CV:
        _require_complete(model)
        kappa, g, a, x = _cv_arrays(model)
        v = _cv_variance(kind, series, kappa, g, a, x)
        return v, -0.5 * float(np.sum(math.log(2 * math.pi) + np.log(v) + series**2 / v))
    raise ValueError("infer supports arima, garch, gjr and egarch models")


def forecast(model, horizon, *, Y0):
    """Forecast an arima or conditional-variance model from observed history Y0.

    For an arima model returns (Y, YMSE): point forecasts for horizon steps (future innovations set to zero, past ones from the fitted recursion) and their mean squared errors from the psi weights. For garch, gjr and egarch it returns the array of variance forecasts (future squared shocks replaced by their expectation; for egarch the log-variance is propagated with zero expected shock terms, which is an approximation of the mean variance).

    Example: forecast(arima(AR=[0.5], Constant=0.1, Variance=1.0), 3, Y0=[0.5, 0.9, 0.2, -0.4, -0.1, 0.6])
    """
    kind = _model_type(model)
    h = scalar(horizon, "horizon", integer=True, positive=True)
    series = _check_series(Y0)
    if kind == "arima":
        _require_complete(model)
        d, ar, ma = _arima_parts(model)
        e_full, _, _ = infer(model, series)
        poly = np.array([1.0, *(-np.asarray(ar))])
        for _ in range(d):
            poly = np.convolve(poly, [1.0, -1.0])
        star = -poly[1:]
        c = float(model["Constant"])
        hist_y, hist_e = list(series), list(e_full)
        out = []
        for _ in range(h):
            val = c + sum(star[i] * hist_y[-1 - i] for i in range(len(star)) if len(hist_y) > i)
            val += sum(ma[j] * hist_e[-1 - j] for j in range(len(ma)) if len(hist_e) > j)
            out.append(val)
            hist_y.append(val)
            hist_e.append(0.0)
        psi = np.zeros(h)
        psi[0] = 1.0
        theta = [1.0, *ma]
        for k in range(1, h):
            psi[k] = (theta[k] if k < len(theta) else 0.0) + sum(star[i] * psi[k - 1 - i] for i in range(min(k, len(star))))
        mse = float(model["Variance"]) * np.cumsum(psi**2)
        return np.array(out), mse
    if kind in _CV:
        _require_complete(model)
        kappa, g, a, x = _cv_arrays(model)
        v, _ = infer(model, series)
        p, q = len(g), len(a)
        if kind == "egarch":
            log_hist = list(np.log(v))
            z_hist = list(series / np.sqrt(v))
            abs_hist = [abs(zv) - _EZ for zv in z_hist]
            out = []
            for _ in range(h):
                val = kappa + sum(g[i] * log_hist[-1 - i] for i in range(p) if len(log_hist) > i)
                for j in range(q):
                    if len(z_hist) > j:
                        val += a[j] * abs_hist[-1 - j] + x[j] * z_hist[-1 - j]
                out.append(math.exp(val))
                log_hist.append(val)
                z_hist.append(0.0)
                abs_hist.append(0.0)
            # future standardized shocks contribute zero in the log scale (see docstring)
            return np.array(out)
        sq = list(series**2)
        neg = [s2 if yy < 0 else 0.0 for s2, yy in zip(sq, series)]
        vh = list(v)
        out = []
        for _ in range(h):
            val = kappa + sum(g[i] * vh[-1 - i] for i in range(p) if len(vh) > i)
            val += sum(a[j] * sq[-1 - j] for j in range(q) if len(sq) > j)
            if x is not None:
                val += sum(x[j] * neg[-1 - j] for j in range(q) if len(neg) > j)
            out.append(val)
            vh.append(val)
            sq.append(val)
            neg.append(0.5 * val)
        return np.array(out)
    raise ValueError("forecast supports arima, garch, gjr and egarch models")


# ------------------------------------------------------------------ VAR analysis

def _var_ready(model):
    if _model_type(model) != "varm":
        raise TypeError("model must be a varm object")
    if any(v is None for lag in model["AR"] for row in lag for v in row):
        raise ValueError("model has unspecified AR coefficients; estimate it first")
    return np.asarray(model["AR"], float), model.get("Covariance")


def irf(model, *, NumObs=20, Method="orthogonalized"):
    """Impulse responses of a fully specified varm object.

    Returns an array indexed by time (0..NumObs-1), shocked series and responding series. Method 'orthogonalized' uses the Cholesky factor of the innovation covariance, 'generalized' scales each column by its own standard deviation; a model without Covariance uses unit innovations.

    Example: irf(varm(AR=[[[0.5, 0.1], [0.0, 0.4]]], Covariance=[[1.0, 0.2], [0.2, 0.5]]), NumObs=4)
    """
    ar, cov = _var_ready(model)
    return armairf(ar.tolist(), [], NumObs=NumObs, InnovCov=cov, Method=Method)


def fevd(model, *, NumObs=20, Method="orthogonalized"):
    """Forecast-error variance decomposition of a fully specified varm object.

    Same layout and Method options as irf; the entry for horizon h, shock s and variable v is the share of the forecast-error variance of v attributed to shock s.

    Example: fevd(varm(AR=[[[0.5, 0.1], [0.0, 0.4]]], Covariance=[[1.0, 0.2], [0.2, 0.5]]), NumObs=4)
    """
    ar, cov = _var_ready(model)
    return armafevd(ar.tolist(), [], NumObs=NumObs, InnovCov=cov, Method=Method)
