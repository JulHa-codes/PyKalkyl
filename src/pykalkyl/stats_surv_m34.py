"""M34 survival models: proportional hazards and accelerated life regression with censored data."""

import math

import numpy as np
from scipy import optimize, stats

from .stats_util_m34 import alpha_value, hessian, jsonable, mat, pinv_cov, vec


def _survival_input(X, time, censoring):
    A = mat(X, "X")
    t = vec(time, "time")
    n = A.shape[0]
    if t.size != n:
        raise ValueError("time must have one entry per row of X")
    if np.any(t <= 0) or not np.all(np.isfinite(t)):
        raise ValueError("time must be finite and positive")
    if not np.all(np.isfinite(A)):
        raise ValueError("X must be finite")
    if censoring is None:
        c = np.zeros(n)
    else:
        c = vec(censoring, "Censoring")
        if c.size != n or not np.all((c == 0) | (c == 1)):
            raise ValueError("Censoring must hold one 0 (event) or 1 (censored) per observation")
    return A, t, c


def _cox_terms(beta, A, t, event, efron):
    p = A.shape[1]
    w = np.exp(np.clip(A @ beta, -700, 700))
    ll, grad, hess = 0.0, np.zeros(p), np.zeros((p, p))
    base = []
    for time in np.unique(t[event]):
        risk = t >= time
        dset = event & (t == time)
        d = int(dset.sum())
        S0 = w[risk].sum()
        S1 = (w[risk, None] * A[risk]).sum(axis=0)
        S2 = (A[risk].T * w[risk]) @ A[risk]
        ll += float((A[dset] @ beta).sum())
        grad += A[dset].sum(axis=0)
        if efron and d > 1:
            T0 = w[dset].sum()
            T1 = (w[dset, None] * A[dset]).sum(axis=0)
            T2 = (A[dset].T * w[dset]) @ A[dset]
            for step in range(d):
                f = step / d
                s0, s1, s2 = S0 - f * T0, S1 - f * T1, S2 - f * T2
                ll -= math.log(s0)
                grad -= s1 / s0
                hess -= s2 / s0 - np.outer(s1, s1) / s0**2
        else:
            ll -= d * math.log(S0)
            grad -= d * S1 / S0
            hess -= d * (S2 / S0 - np.outer(S1, S1) / S0**2)
        base.append((time, d / S0))
    return ll, grad, hess, base


def fitcox(X, time, *, Censoring=None, Ties="breslow"):
    """Fit a Cox proportional-hazards regression by Newton-Raphson on the partial likelihood.

    X holds covariates in rows, time the follow-up times (positive) and Censoring a 0/1 vector with 1 marking censored observations (default: all events). Ties are handled by Breslow's or Efron's approximation ('breslow', 'efron'). Returns a dict with Coefficients, SE, ZStat, PValue, CoefficientCovariance (inverse observed information), LogLikelihood (partial), NullLogLikelihood, LRStat and LRPValue (likelihood-ratio test against beta=0), HazardRatio, Ties, NumEvents, NumIterations and BaselineHazard (Breslow cumulative hazard at covariate value zero, as Time and CumulativeHazard lists).

    Example: fitcox([[0.5], [1.2], [0.3], [2.1], [1.7], [0.9], [1.4], [0.2]], [5, 8, 3, 12, 9, 6, 11, 4], Censoring=[0, 0, 1, 0, 0, 1, 0, 0])
    """
    A, t, c = _survival_input(X, time, Censoring)
    ties = str(Ties).lower()
    if ties not in ("breslow", "efron"):
        raise ValueError("Ties must be 'breslow' or 'efron'")
    efron = ties == "efron"
    event = c == 0
    if not event.any():
        raise ValueError("At least one uncensored observation is required")
    p = A.shape[1]
    beta = np.zeros(p)
    ll, grad, hess, base = _cox_terms(beta, A, t, event, efron)
    ll0 = ll
    iterations = 0
    for iterations in range(1, 101):
        try:
            step = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:
            raise ValueError("The information matrix is singular; covariates may be collinear")
        scale = 1.0
        while scale > 1e-10:
            trial = beta + scale * step
            new = _cox_terms(trial, A, t, event, efron)
            if np.isfinite(new[0]) and new[0] >= ll - 1e-12:
                break
            scale /= 2
        else:
            break
        done = abs(new[0] - ll) < 1e-13 * (abs(ll) + 1) and np.max(np.abs(scale * step)) < 1e-9
        beta, (ll, grad, hess, base) = trial, new
        if done:
            break
    cov = np.linalg.inv(-hess)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    lr = 2 * (ll - ll0)
    return jsonable({
        "Coefficients": beta, "SE": se, "ZStat": z, "PValue": 2 * stats.norm.sf(abs(z)), "CoefficientCovariance": cov,
        "LogLikelihood": ll, "NullLogLikelihood": ll0, "LRStat": lr, "LRPValue": float(stats.chi2.sf(lr, p)),
        "HazardRatio": np.exp(beta), "Ties": ties, "NumEvents": int(event.sum()), "NumObservations": int(A.shape[0]),
        "NumIterations": iterations, "DispersionEstimated": False,
        "BaselineHazard": {"Time": [b[0] for b in base], "CumulativeHazard": np.cumsum([b[1] for b in base])},
    })


def _limits(model, alpha, delta, skip, kind):
    if not isinstance(model, dict) or "Coefficients" not in model or "SE" not in model:
        raise TypeError(f"model must be a dict created by {kind}")
    a = alpha_value(alpha)
    beta = np.asarray(model["Coefficients"], float)[skip:]
    se = np.asarray(model["SE"], float)[skip:]
    if beta.size == 0:
        raise ValueError("The model has no covariates")
    d = np.ones_like(beta) if delta is None else np.broadcast_to(vec(delta, "Delta"), beta.shape).astype(float)
    z = stats.norm.ppf(1 - a / 2)
    ci = np.sort(np.column_stack((np.exp((beta - z * se) * d), np.exp((beta + z * se) * d))), axis=1)
    return np.exp(beta * d), ci


def hazardratio(model, *, Alpha=0.05, Delta=None):
    """Hazard ratios exp(beta*delta) with Wald confidence limits for a fitted proportional-hazards model.

    model is a dict from fitcox. Delta is the change in each covariate (scalar or one value per coefficient, default 1). The limits are exp((beta -/+ z*se)*delta), ordered so that the lower one comes first. Returns (ratios, intervals) with intervals as a p-by-2 array.

    Example: hazardratio(fitcox([[0.5], [1.2], [0.3], [2.1], [1.7], [0.9], [1.4], [0.2]], [5, 8, 3, 12, 9, 6, 11, 4], Censoring=[0, 0, 1, 0, 0, 1, 0, 0]), Delta=2)
    """
    return _limits(model, Alpha, Delta, 0, "fitcox")


_AFT = {
    "weibull": (lambda z: z - np.exp(z), lambda z: -np.exp(z)),
    "lognormal": (lambda z: stats.norm.logpdf(z), lambda z: stats.norm.logsf(z)),
    "loglogistic": (lambda z: z - 2 * np.logaddexp(0, z), lambda z: -np.logaddexp(0, z)),
    "exponential": (lambda z: z - np.exp(z), lambda z: -np.exp(z)),
}


def fitacclife(X, time, *, Censoring=None, Distribution="weibull"):
    """Fit an accelerated-life regression log(T) = intercept + X*beta + sigma*e by maximum likelihood.

    The error e follows the standard smallest-extreme-value law (Distribution 'weibull'; 'exponential' fixes sigma at 1), the normal law ('lognormal') or the logistic law ('loglogistic'). Censoring marks right-censored times with 1. Returns a dict with Coefficients (intercept first), SE, Sigma, LogSigma, CoefficientCovariance (over the coefficients and log sigma), LogLikelihood, AIC, BIC, ZStat and PValue. A positive coefficient lengthens survival time by the factor exp(beta) per unit increase of its covariate.

    Example: fitacclife([[0.5], [1.2], [0.3], [2.1], [1.7], [0.9], [1.4], [0.2]], [5, 8, 3, 12, 9, 6, 11, 4], Censoring=[0, 0, 1, 0, 0, 1, 0, 0])
    """
    A, t, c = _survival_input(X, time, Censoring)
    law = str(Distribution).lower()
    if law not in _AFT:
        raise ValueError("Distribution must be 'weibull', 'lognormal', 'loglogistic' or 'exponential'")
    n = A.shape[0]
    design = np.column_stack((np.ones(n), A))
    k = design.shape[1]
    y = np.log(t)
    event = c == 0
    if not event.any():
        raise ValueError("At least one uncensored observation is required")
    log_f, log_s = _AFT[law]
    fixed = law == "exponential"

    def nll(theta):
        log_sigma = 0.0 if fixed else theta[k]
        z = (y - design @ theta[:k]) / math.exp(log_sigma)
        value = np.sum(log_f(z[event]) - log_sigma - y[event]) + np.sum(log_s(z[~event]))
        return -float(value) if np.isfinite(value) else 1e300

    start = np.linalg.lstsq(design, y, rcond=None)[0]
    theta = np.append(start, [] if fixed else [math.log(float(np.std(y - design @ start)) or 1.0)])
    for method, options in (("BFGS", {"gtol": 1e-9}), ("Nelder-Mead", {"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000}),
                            ("BFGS", {"gtol": 1e-10})):
        theta = optimize.minimize(nll, theta, method=method, options=options).x
    cov = pinv_cov(hessian(nll, theta, rel=1e-5))
    beta = theta[:k]
    sigma = 1.0 if fixed else math.exp(theta[k])
    se = np.sqrt(np.diag(cov))[:k]
    z = beta / se
    ll = -nll(theta)
    return jsonable({
        "Coefficients": beta, "SE": se, "ZStat": z, "PValue": 2 * stats.norm.sf(abs(z)), "Sigma": sigma,
        "LogSigma": math.log(sigma), "CoefficientCovariance": cov, "LogLikelihood": ll,
        "AIC": -2 * ll + 2 * theta.size, "BIC": -2 * ll + theta.size * math.log(n), "Distribution": law,
        "NumObservations": n, "DispersionEstimated": False,
    })


def accelfactor(model, *, Alpha=0.05, Delta=None):
    """Acceleration factors exp(beta*delta) of the covariates in a fitted accelerated-life model.

    model is a dict from fitacclife. The intercept is skipped. Delta is the covariate change (scalar or one value per covariate, default 1). The limits are exp((beta -/+ z*se)*delta). Returns (factors, intervals); a factor above 1 stretches survival times.

    Example: accelfactor(fitacclife([[0.5], [1.2], [0.3], [2.1], [1.7], [0.9], [1.4], [0.2]], [5, 8, 3, 12, 9, 6, 11, 4], Censoring=[0, 0, 1, 0, 0, 1, 0, 0]))
    """
    if not isinstance(model, dict) or "Sigma" not in model:
        raise TypeError("model must be a dict created by fitacclife")
    return _limits(model, Alpha, Delta, 1, "fitacclife")
