"""M34 regression helpers: generalized linear fits, coefficient inference, feasible GLS, multiple comparisons, sphericity."""

import math

import numpy as np
from scipy import special, stats

from .stats_util_m34 import alpha_value, jsonable, mat, num, scalar, vec


# ------------------------------------------------------------------ generalized linear model

def _links():
    return {
        "identity": (lambda m: m, lambda e: e, lambda e: np.ones_like(e)),
        "log": (np.log, np.exp, np.exp),
        "logit": (lambda m: np.log(m / (1 - m)), lambda e: special.expit(e), lambda e: special.expit(e) * special.expit(-e)),
        "probit": (stats.norm.ppf, stats.norm.cdf, stats.norm.pdf),
        "cloglog": (lambda m: np.log(-np.log1p(-m)), lambda e: -np.expm1(-np.exp(e)), lambda e: np.exp(e - np.exp(e))),
        "reciprocal": (lambda m: 1 / m, lambda e: 1 / e, lambda e: -1 / e**2),
    }


_FAMILIES = {
    "normal": ("identity", lambda m: np.ones_like(m)),
    "binomial": ("logit", lambda m: m * (1 - m)),
    "poisson": ("log", lambda m: m),
    "gamma": ("reciprocal", lambda m: m**2),
    "inversegaussian": ("inversesquare", lambda m: m**3),
}


def _unit_deviance(family, y, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "normal":
            return (y - mu) ** 2
        if family == "binomial":
            a = np.where(y > 0, y * np.log(y / mu), 0.0)
            b = np.where(y < 1, (1 - y) * np.log((1 - y) / (1 - mu)), 0.0)
            return 2 * (a + b)
        if family == "poisson":
            return 2 * (np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu))
        if family == "gamma":
            return 2 * (-np.log(y / mu) + (y - mu) / mu)
        return (y - mu) ** 2 / (y * mu**2)


def _irls(X, y, family, link_name, pw, maxiter=200, tol=1e-14):
    links = _links()
    links["inversesquare"] = (lambda m: 1 / m**2, lambda e: 1 / np.sqrt(e), lambda e: -0.5 * e ** (-1.5))
    g, ginv, dmu = links[link_name]
    var = _FAMILIES[family][1]
    n = X.shape[0]
    if family == "binomial":
        mu = (pw * y + 0.5) / (pw + 1)
    elif family == "poisson":
        mu = y + 0.5
    elif family == "normal":
        mu = y.copy()
    else:
        mu = y.copy()
    eta = g(mu)
    beta = np.zeros(X.shape[1])
    dev_old = np.inf
    iterations = 0
    for iterations in range(1, maxiter + 1):
        d = dmu(eta)
        z = eta + (y - mu) / d
        W = pw * d**2 / var(mu)
        root = np.sqrt(W)
        new, *_ = np.linalg.lstsq(X * root[:, None], z * root, rcond=None)
        eta = X @ new
        mu = ginv(eta)
        if family == "binomial":
            mu = np.clip(mu, 1e-12, 1 - 1e-12)
        dev = float(np.sum(pw * _unit_deviance(family, y, mu)))
        beta = new
        if abs(dev - dev_old) <= tol * (abs(dev) + 0.1):
            break
        dev_old = dev
    d = dmu(eta)
    W = pw * d**2 / var(mu)
    info = (X * W[:, None]).T @ X
    return beta, mu, eta, dev, info, iterations


def fitglm(X, y, *, Distribution="normal", Link=None, Intercept=True, BinomialSize=None, Weights=None,
           EstimateDispersion=None):
    """Fit a generalized linear model by iteratively reweighted least squares.

    X is an n-by-p predictor matrix (a vector is one predictor) and y the response. Distribution is 'normal', 'binomial', 'poisson', 'gamma' or 'inverse gaussian'; Link defaults to the canonical one (identity, logit, log, reciprocal, inverse square) and may be 'identity', 'log', 'logit', 'probit', 'cloglog' or 'reciprocal'. For binomial data pass counts in y together with BinomialSize, or 0/1 values without it. Weights are prior weights. The dispersion is fixed at 1 for binomial and Poisson unless EstimateDispersion is true, and estimated from Pearson residuals otherwise. Returns a dict with Coefficients, SE, TStat, PValue, CoefficientCovariance, CoefficientNames, Fitted, Residuals (Raw, Pearson, Deviance), Deviance, NullDeviance, DFE, Dispersion, DispersionEstimated, LogLikelihood, AIC, BIC (log-likelihood fields are None for gamma and inverse Gaussian).

    Example: fitglm([[0.5], [1.0], [1.5], [2.0], [2.5], [3.0]], [1, 2, 2, 5, 7, 12], Distribution="poisson")
    """
    A = mat(X, "X")
    yv = vec(y, "y")
    n = A.shape[0]
    if yv.size != n:
        raise ValueError("y must have one entry per row of X")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(yv))):
        raise ValueError("X and y must be finite")
    family = str(Distribution).lower().replace(" ", "").replace("_", "")
    if family not in _FAMILIES:
        raise ValueError("Distribution must be 'normal', 'binomial', 'poisson', 'gamma' or 'inverse gaussian'")
    link = _FAMILIES[family][0] if Link is None else str(Link).lower()
    if link not in _links() and link != "inversesquare":
        raise ValueError("Link must be identity, log, logit, probit, cloglog or reciprocal")
    pw = np.ones(n) if Weights is None else vec(Weights, "Weights")
    if pw.size != n or np.any(pw <= 0):
        raise ValueError("Weights must be positive, one per observation")
    response = yv
    if family == "binomial":
        if BinomialSize is not None:
            size = vec(BinomialSize, "BinomialSize")
            if size.size != n or np.any(size < 1) or np.any(yv < 0) or np.any(yv > size):
                raise ValueError("BinomialSize must be at least the counts in y")
            response = yv / size
            pw = pw * size
        elif np.any((yv < 0) | (yv > 1)):
            raise ValueError("Binomial y must lie in [0, 1] unless BinomialSize is given")
    elif family == "poisson" and (np.any(yv < 0)):
        raise ValueError("Poisson y must be nonnegative")
    elif family in ("gamma", "inversegaussian") and np.any(yv <= 0):
        raise ValueError(f"{family} y must be positive")
    design = np.column_stack((np.ones(n), A)) if Intercept else A
    p = design.shape[1]
    if n <= p and family == "normal":
        raise ValueError("More observations than coefficients are required")
    beta, mu, eta, dev, info, iterations = _irls(design, response, family, link, pw)
    var = _FAMILIES[family][1]
    dfe = n - p
    estimated = bool(EstimateDispersion) if EstimateDispersion is not None else family not in ("binomial", "poisson")
    pearson = (response - mu) / np.sqrt(var(mu))
    dispersion = float(np.sum(pw * pearson**2) / dfe) if estimated else 1.0
    cov = dispersion * np.linalg.inv(info)
    se = np.sqrt(np.diag(cov))
    stat = beta / se
    pvals = 2 * (stats.t.sf(abs(stat), dfe) if estimated else stats.norm.sf(abs(stat)))
    links = _links()
    links["inversesquare"] = (None, lambda e: 1 / np.sqrt(e), None)
    if Intercept:
        ones = np.ones((n, 1))
        _, _, _, null_dev, _, _ = _irls(ones, response, family, link, pw)
        null_dfe = n - 1
    else:
        null_mu = links[link][1](np.zeros(n))
        null_dev = float(np.sum(pw * _unit_deviance(family, response, null_mu)))
        null_dfe = n
    loglik = None
    if family == "normal":
        w = pw
        rss = float(np.sum(w * (response - mu) ** 2))
        loglik = float(-0.5 * n * (math.log(2 * math.pi * rss / n) + 1) + 0.5 * np.sum(np.log(w)))
    elif family == "binomial":
        counts = response * pw
        loglik = float(np.sum(stats.binom.logpmf(np.round(counts), np.round(pw), mu)))
    elif family == "poisson":
        loglik = float(np.sum(stats.poisson.logpmf(np.round(response), mu)))
    k_par = p + (1 if estimated else 0)
    names = (["(Intercept)"] if Intercept else []) + [f"x{j + 1}" for j in range(A.shape[1])]
    return jsonable({
        "Coefficients": beta, "SE": se, "TStat": stat, "PValue": pvals, "CoefficientCovariance": cov,
        "CoefficientNames": names, "Fitted": mu, "Residuals": {
            "Raw": response - mu, "Pearson": pearson,
            "Deviance": np.sign(response - mu) * np.sqrt(np.maximum(pw * _unit_deviance(family, response, mu), 0))},
        "Deviance": dev, "NullDeviance": null_dev, "NullDFE": null_dfe, "DFE": dfe, "NumObservations": n,
        "NumCoefficients": p, "Dispersion": dispersion, "DispersionEstimated": estimated,
        "Distribution": {"inversegaussian": "inverse gaussian"}.get(family, family), "Link": link, "Intercept": bool(Intercept),
        "LogLikelihood": loglik,
        "AIC": None if loglik is None else -2 * loglik + 2 * k_par,
        "BIC": None if loglik is None else -2 * loglik + k_par * math.log(n),
        "NumIterations": iterations,
    })


def _model_parts(model):
    """Coefficients, standard errors, covariance (or None), degrees of freedom (or None) of a fitted model."""
    if isinstance(model, dict):
        if "Coefficients" not in model:
            raise TypeError("model dict must contain Coefficients")
        beta = np.asarray(model["Coefficients"], float).ravel()
        cov = model.get("CoefficientCovariance")
        cov = None if cov is None else np.asarray(cov, float)
        se = np.asarray(model["SE"], float).ravel() if model.get("SE") is not None else (
            np.sqrt(np.diag(cov)) if cov is not None else None)
        if se is None:
            raise ValueError("model needs SE or CoefficientCovariance")
        df = model.get("DFE") if model.get("DispersionEstimated", True) else None
        return beta, se, cov, df, bool(model.get("Intercept", True))
    if all(hasattr(model, a) for a in ("coefficients", "standard_errors", "df_error")):
        return (np.asarray(model.coefficients, float), np.asarray(model.standard_errors, float), None,
                int(model.df_error), bool(getattr(model, "intercept", True)))
    raise TypeError("model must be a fitted-model dict (e.g. from fitglm) or a linear model object")


def coefCI(model, *, Alpha=0.05):
    """Confidence intervals for the coefficients of a fitted model.

    model is a dict from fitglm or a linear model object with coefficients, standard errors and error degrees of freedom. Intervals are coefficient +/- critical value * standard error, using the t distribution when the dispersion was estimated and the normal distribution otherwise. Returns an array with one row [lower, upper] per coefficient.

    Example: coefCI(fitglm([[1], [2], [3], [4], [5], [6]], [1.2, 1.9, 3.2, 3.8, 5.1, 6.3]))
    """
    a = alpha_value(Alpha)
    beta, se, _, df, _ = _model_parts(model)
    crit = stats.t.ppf(1 - a / 2, df) if df is not None else stats.norm.ppf(1 - a / 2)
    return np.column_stack((beta - crit * se, beta + crit * se))


def coefTest(model, H=None, C=None):
    """Joint Wald test of linear hypotheses H*beta = C on the coefficients of a fitted model.

    model must be a dict from fitglm (it needs CoefficientCovariance). H has one row per hypothesis (default: all non-intercept coefficients are zero) and C the right-hand side (default zeros). The statistic is (H*b-C)'*inv(H*V*H')*(H*b-C)/r; it is referred to an F(r, DFE) distribution when the dispersion was estimated and, multiplied by r, to a chi-square(r) distribution otherwise. Returns (p, stat, r) where stat is the F value or the chi-square value respectively.

    Example: coefTest(fitglm([[1], [2], [3], [4], [5], [6]], [1.2, 1.9, 3.2, 3.8, 5.1, 6.3]))
    """
    beta, _, cov, df, intercept = _model_parts(model)
    if cov is None:
        raise ValueError("model must carry CoefficientCovariance (use fitglm)")
    k = beta.size
    if H is None:
        H = np.eye(k)[1:] if intercept else np.eye(k)
    H = mat(H, "H")
    if H.shape[1] != k:
        raise ValueError("H must have one column per coefficient")
    c = np.zeros(H.shape[0]) if C is None else vec(C, "C")
    if c.size != H.shape[0]:
        raise ValueError("C must have one entry per row of H")
    diff = H @ beta - c
    middle = H @ cov @ H.T
    r = int(np.linalg.matrix_rank(H))
    f = float(diff @ np.linalg.solve(middle, diff)) / r
    if df is not None:
        return float(stats.f.sf(f, r, df)), f, r
    return float(stats.chi2.sf(f * r, r)), f * r, r


def devianceTest(model):
    """Compare a fitted generalized linear model with its intercept-only counterpart.

    model is a dict from fitglm. The deviance drop NullDeviance - Deviance is tested on the number of extra coefficients: as a chi-square value when the dispersion is fixed, and as an F value (drop per degree of freedom divided by the estimated dispersion) otherwise. Returns (p, stat, df).

    Example: devianceTest(fitglm([[0.5], [1.0], [1.5], [2.0], [2.5], [3.0]], [1, 2, 2, 5, 7, 12], Distribution="poisson"))
    """
    if not isinstance(model, dict) or "NullDeviance" not in model:
        raise TypeError("model must be a dict created by fitglm")
    df = model["NullDFE"] - model["DFE"]
    if df <= 0:
        raise ValueError("The model has no coefficients beyond the null model")
    drop = model["NullDeviance"] - model["Deviance"]
    if model["DispersionEstimated"]:
        f = drop / df / model["Dispersion"]
        return float(stats.f.sf(f, df, model["DFE"])), float(f), int(df)
    return float(stats.chi2.sf(drop, df)), float(drop), int(df)


def coefci(estimates, covariance, *, Alpha=0.05, DF=None):
    """Wald confidence intervals from a coefficient vector and its covariance matrix.

    estimates is the p-vector of coefficients and covariance the p-by-p covariance of the estimator. The critical value comes from the normal distribution, or from the t distribution when DF is given. Returns a p-by-2 array of [lower, upper].

    Example: coefci([1.2, -0.4], [[0.04, 0.0], [0.0, 0.01]])
    """
    b = vec(estimates, "estimates")
    V = mat(covariance, "covariance")
    if V.shape != (b.size, b.size):
        raise ValueError("covariance must be p-by-p for p estimates")
    a = alpha_value(Alpha)
    se = np.sqrt(np.diag(V))
    crit = stats.norm.ppf(1 - a / 2) if DF is None else stats.t.ppf(1 - a / 2, scalar(DF, "DF", positive=True))
    return np.column_stack((b - crit * se, b + crit * se))


def coeftest(estimates, covariance, *, DF=None):
    """Individual tests that each coefficient is zero, from estimates and their covariance matrix.

    Returns (se, stat, p): standard errors, ratios estimate/se and two-sided p-values from the normal distribution, or from the t distribution when DF is given.

    Example: coeftest([1.2, -0.4], [[0.04, 0.0], [0.0, 0.01]])
    """
    b = vec(estimates, "estimates")
    V = mat(covariance, "covariance")
    if V.shape != (b.size, b.size):
        raise ValueError("covariance must be p-by-p for p estimates")
    se = np.sqrt(np.diag(V))
    stat = b / se
    p = 2 * (stats.norm.sf(abs(stat)) if DF is None else stats.t.sf(abs(stat), scalar(DF, "DF", positive=True)))
    return se, stat, p


# ------------------------------------------------------------------ feasible GLS

def fgls(X, y, *, InnovMdl="AR", ARLags=1, NumIter=1, Intercept=True):
    """Feasible generalized least squares with autoregressive or heteroscedastic errors.

    InnovMdl 'AR' runs Cochrane-Orcutt steps: the residuals of the current fit are regressed on their own ARLags lags, the data are quasi-differenced with those coefficients (losing the first ARLags rows) and re-fitted. 'HC0', 'HC1', 'HC2' or 'HC3' weight each observation by the inverse of the squared residual, scaled by n/(n-k), 1/(1-h) or 1/(1-h)^2 (h = leverage). The step repeats NumIter times. Returns (coefficients, se, covariance) with covariance = s^2 inv(X'X) of the transformed regression for 'AR' and inv(X'WX) for the weighted forms.

    Example: fgls([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]], [2.1, 3.9, 6.2, 7.8, 10.3, 11.9, 14.2, 15.8], InnovMdl="HC0")
    """
    A = mat(X, "X")
    yv = vec(y, "y")
    n = A.shape[0]
    if yv.size != n:
        raise ValueError("y must have one entry per row of X")
    design = np.column_stack((np.ones(n), A)) if Intercept else A
    k = design.shape[1]
    model = str(InnovMdl).upper()
    iters = scalar(NumIter, "NumIter", integer=True, positive=True)
    beta = np.linalg.lstsq(design, yv, rcond=None)[0]
    if model == "AR":
        p = scalar(ARLags, "ARLags", integer=True, positive=True)
        if n - p <= k:
            raise ValueError("Too few observations for the requested lags")
        for _ in range(iters):
            e = yv - design @ beta
            lagged = np.column_stack([e[p - j - 1:n - j - 1] for j in range(p)])
            phi = np.linalg.lstsq(lagged, e[p:], rcond=None)[0]
            ys = yv[p:] - sum(phi[j] * yv[p - j - 1:n - j - 1] for j in range(p))
            Xs = design[p:] - sum(phi[j] * design[p - j - 1:n - j - 1] for j in range(p))
            beta = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        resid = ys - Xs @ beta
        s2 = float(resid @ resid) / (len(ys) - k)
        cov = s2 * np.linalg.inv(Xs.T @ Xs)
    elif model in ("HC0", "HC1", "HC2", "HC3"):
        for _ in range(iters):
            e = yv - design @ beta
            h = np.einsum("ij,ij->i", design @ np.linalg.pinv(design.T @ design), design)
            omega = e**2
            if model == "HC1":
                omega = omega * n / (n - k)
            elif model == "HC2":
                omega = omega / (1 - h)
            elif model == "HC3":
                omega = omega / (1 - h) ** 2
            omega = np.maximum(omega, 1e-12 * max(omega.mean(), 1e-300))
            w = 1.0 / omega
            Xw = design * w[:, None]
            cov = np.linalg.inv(design.T @ Xw)
            beta = cov @ (Xw.T @ yv)
    else:
        raise ValueError("InnovMdl must be 'AR', 'HC0', 'HC1', 'HC2' or 'HC3'")
    return beta, np.sqrt(np.diag(cov)), cov


# ------------------------------------------------------------------ multiple comparisons

def multcompare(y, group, *, Alpha=0.05, CriticalValueType="tukey-kramer"):
    """Pairwise comparison of group means after a one-way analysis of variance.

    y holds the observations and group a label per observation (numbers or strings). The pooled mean square error and its degrees of freedom come from the one-way fit. CriticalValueType is 'tukey-kramer' (studentized range), 'lsd', 'bonferroni', 'dunn-sidak' or 'scheffe'. Returns (comparisons, means, names): comparisons has one row [i, j, lower, difference, upper, p] per pair i<j (1-based, in sorted label order; difference = mean_i - mean_j), means has [mean, standard error] per group.

    Example: multcompare([4.1, 3.8, 4.4, 5.2, 5.6, 5.1, 6.3, 6.8, 6.1], [1, 1, 1, 2, 2, 2, 3, 3, 3])
    """
    data = vec(y, "y", 2)
    labels = np.asarray(group).ravel()
    if labels.size != data.size:
        raise ValueError("group must have one label per observation")
    a = alpha_value(Alpha)
    names, inverse = np.unique(labels, return_inverse=True)
    g = names.size
    if g < 2:
        raise ValueError("At least two groups are required")
    counts = np.bincount(inverse).astype(float)
    means = np.bincount(inverse, weights=data) / counts
    dfe = data.size - g
    if dfe < 1:
        raise ValueError("Need more observations than groups")
    mse = float(np.sum((data - means[inverse]) ** 2) / dfe)
    kind = str(CriticalValueType).lower()
    pairs = [(i, j) for i in range(g) for j in range(i + 1, g)]
    m = len(pairs)
    rows = []
    for i, j in pairs:
        diff = means[i] - means[j]
        se = math.sqrt(mse * (1 / counts[i] + 1 / counts[j]))
        t = abs(diff) / se if se > 0 else np.inf
        if kind == "tukey-kramer":
            crit = stats.studentized_range.ppf(1 - a, g, dfe) / math.sqrt(2)
            p = float(stats.studentized_range.sf(t * math.sqrt(2), g, dfe))
        elif kind == "lsd":
            crit = stats.t.ppf(1 - a / 2, dfe)
            p = 2 * stats.t.sf(t, dfe)
        elif kind == "bonferroni":
            crit = stats.t.ppf(1 - a / (2 * m), dfe)
            p = min(1.0, 2 * stats.t.sf(t, dfe) * m)
        elif kind == "dunn-sidak":
            crit = stats.t.ppf(1 - (1 - (1 - a) ** (1.0 / m)) / 2, dfe)
            p = 1 - (1 - 2 * stats.t.sf(t, dfe)) ** m
        elif kind == "scheffe":
            crit = math.sqrt((g - 1) * stats.f.ppf(1 - a, g - 1, dfe))
            p = float(stats.f.sf(t**2 / (g - 1), g - 1, dfe))
        else:
            raise ValueError("CriticalValueType must be tukey-kramer, lsd, bonferroni, dunn-sidak or scheffe")
        rows.append([i + 1, j + 1, diff - crit * se, diff, diff + crit * se, float(p)])
    return np.array(rows), np.column_stack((means, np.sqrt(mse / counts))), [str(v) for v in names.tolist()]


# ------------------------------------------------------------------ repeated measures

def _sphericity_parts(Y, C):
    data = mat(Y, "Y", 3)
    n, t = data.shape
    if t < 3:
        raise ValueError("Y needs at least three repeated-measure columns")
    if C is None:
        q_mat, _ = np.linalg.qr(np.column_stack((np.ones(t), np.eye(t)[:, : t - 1])))
        contrast = q_mat[:, 1:t].T
    else:
        contrast = mat(C, "C")
        if contrast.shape[1] != t:
            raise ValueError("C must have one column per repeated measure")
        contrast = np.linalg.qr(contrast.T)[0].T
    S = np.cov(data, rowvar=False)
    sigma = contrast @ S @ contrast.T
    return n, contrast.shape[0], sigma


def mauchly(Y, *, C=None):
    """Mauchly's sphericity test for repeated measurements.

    Y has one row per subject and one column per condition (at least three). The sample covariance is projected onto an orthonormal basis of contrasts (default: orthogonal to the constant vector; a custom C is orthonormalized). With q contrasts and Sigma the projected covariance, W = det(Sigma)/(trace(Sigma)/q)^q, and -(n-1-(2q^2+q+2)/(6q))*log(W) is compared to chi-square with q(q+1)/2-1 degrees of freedom. Returns (p, W, chi2, df).

    Example: mauchly([[10, 12, 15], [9, 13, 14], [11, 12, 17], [8, 10, 12], [12, 15, 16], [10, 11, 15], [9, 12, 13]])
    """
    n, q, sigma = _sphericity_parts(Y, C)
    det = float(np.linalg.det(sigma))
    w = det / (np.trace(sigma) / q) ** q
    w = min(max(w, 1e-300), 1.0)
    chi2 = -(n - 1 - (2 * q * q + q + 2) / (6.0 * q)) * math.log(w)
    df = q * (q + 1) // 2 - 1
    return float(stats.chi2.sf(chi2, df)), float(w), float(chi2), int(df)


def epsilon(Y, *, C=None):
    """Sphericity correction factors for repeated-measures degrees of freedom.

    Y has one row per subject and one column per condition (at least three); C optionally supplies contrasts as in mauchly. With Sigma the projected covariance (q contrasts), the Greenhouse-Geisser factor is trace(Sigma)^2/(q*trace(Sigma^2)), the Huynh-Feldt factor is (n*q*gg-2)/(q*(n-1-q*gg)) capped at 1, and the lower bound is 1/q. Returns (gg, hf, lb).

    Example: epsilon([[10, 12, 15], [9, 13, 14], [11, 12, 17], [8, 10, 12], [12, 15, 16], [10, 11, 15], [9, 12, 13]])
    """
    n, q, sigma = _sphericity_parts(Y, C)
    gg = float(np.trace(sigma) ** 2 / (q * np.trace(sigma @ sigma)))
    denom = q * (n - 1 - q * gg)
    hf = 1.0 if denom <= 0 else min(1.0, (n * q * gg - 2) / denom)
    return gg, float(max(hf, 1.0 / q)), 1.0 / q
