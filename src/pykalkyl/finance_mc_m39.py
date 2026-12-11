"""Stochastic simulation and Monte-Carlo pricing (M39).

Every command takes an optional integer Seed and is deterministic with it (numpy Generator). Standard errors
treat the samples as independent; antithetic pairs are averaged before the error is computed. For Sobol sampling
the reported error is the naive i.i.d. figure and is only indicative.
"""

import warnings

import numpy as np
from scipy.stats import norm, qmc

from .finance_util_m34 import choice, matrix, option_sign, real, scalar, vector

_MAX_ELEMENTS = 40_000_000
_SAMPLING = ("pseudo", "antithetic", "sobol")


# ---------------------------------------------------------------------------------------------------- helpers

def _rng(seed):
    if seed is None:
        return np.random.default_rng()
    value = scalar(seed, "Seed")
    if value != int(value) or value < 0:
        raise ValueError("Seed must be a nonnegative integer")
    return np.random.default_rng(int(value))


def _int(value, name, minimum=1, maximum=None):
    number = scalar(value, name)
    if number != int(number) or number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{name} must be an integer >= {minimum}" + (f" and <= {maximum}" if maximum else ""))
    return int(number)


def _pos(value, name):
    number = scalar(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _nonneg(value, name):
    number = scalar(value, name)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _size(n, d=1):
    if n * d > _MAX_ELEMENTS:
        raise ValueError("Simulation too large: reduce NumPaths or Steps")


def _conf(value):
    c = scalar(value, "Confidence")
    if not 0 < c < 1:
        raise ValueError("Confidence must lie strictly between 0 and 1")
    return c


def _draw(rng, n, d, sampling):
    """Standard normal draws of shape (n, d); the second half mirrors the first for antithetic sampling."""
    sampling = choice(sampling, _SAMPLING, "Sampling")
    _size(n, d)
    if sampling == "pseudo":
        return rng.standard_normal((n, d))
    if sampling == "antithetic":
        if n % 2:
            raise ValueError("NumPaths must be even for antithetic sampling")
        half = rng.standard_normal((n // 2, d))
        return np.vstack([half, -half])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = qmc.Sobol(d, scramble=True, seed=rng).random(n)
    return norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))


def _collapse(values, sampling):
    if choice(sampling, _SAMPLING, "Sampling") == "antithetic":
        h = len(values) // 2
        return (values[:h] + values[h:]) / 2
    return values


def _summary(samples, confidence, key="Price"):
    samples = np.asarray(samples, dtype=float)
    if samples.size < 2:
        raise ValueError("At least two samples are required")
    mean = float(samples.mean())
    se = float(samples.std(ddof=1) / np.sqrt(samples.size))
    z = norm.ppf(0.5 + confidence / 2)
    return {key: mean, "StdErr": se, "CILow": mean - z * se, "CIHigh": mean + z * se, "NumSamples": int(samples.size)}


def _market(S0, K, r, T, sigma, div):
    return (_pos(S0, "S0"), _pos(K, "Strike"), scalar(r, "Rate"), _pos(T, "Time"), _pos(sigma, "Volatility"),
            scalar(div, "DividendYield"))


def _terminal(S0, r, q, sigma, T, z):
    return S0 * np.exp((r - q - 0.5 * sigma * sigma) * T + sigma * np.sqrt(T) * z)


def _correlation(corr, n):
    c = matrix(corr, "Corr", n, n)
    if c.shape != (n, n) or not np.allclose(c, c.T, atol=1e-10) or not np.allclose(np.diag(c), 1, atol=1e-10):
        raise ValueError("Corr must be a symmetric correlation matrix with unit diagonal")
    w, v = np.linalg.eigh(c)
    if w.min() < -1e-10:
        raise ValueError("Corr must be positive semidefinite")
    return v * np.sqrt(np.maximum(w, 0))


def _per_asset(value, n, name):
    arr = real(value, name).reshape(-1)
    if arr.size == 1:
        arr = np.full(n, arr[0])
    if arr.size != n:
        raise ValueError(f"{name} must be a scalar or have one entry per asset")
    return arr


# ------------------------------------------------------------------------------------------- path simulation

def mcGbmPaths(S0, Mu, Sigma, Time, Steps, NumPaths, Seed=None, Sampling="pseudo"):
    """Geometric Brownian motion paths (exact log-normal stepping), one path per row including the start value.

    Mu is the drift of the price, Sigma the volatility, Sampling 'pseudo', 'antithetic' or 'sobol'.

    Example: mcGbmPaths(100, 0.05, 0.2, 1, 12, 5, 42)
    """
    s0, mu, sig, T = _pos(S0, "S0"), scalar(Mu, "Mu"), _pos(Sigma, "Sigma"), _pos(Time, "Time")
    n, m = _int(NumPaths, "NumPaths"), _int(Steps, "Steps")
    dt = T / m
    z = _draw(_rng(Seed), n, m, Sampling)
    logs = np.cumsum((mu - 0.5 * sig * sig) * dt + sig * np.sqrt(dt) * z, axis=1)
    return s0 * np.exp(np.hstack([np.zeros((n, 1)), logs]))


def mcCorrelatedGbmPaths(S0, Mu, Sigma, Corr, Time, Steps, NumPaths, Seed=None):
    """Correlated multi-asset GBM paths via a factor of the correlation matrix, shape (paths, steps+1, assets).

    S0, Mu and Sigma are vectors (Mu and Sigma may be scalars), Corr the correlation matrix.

    Example: mcCorrelatedGbmPaths([100, 50], 0.05, [0.2, 0.3], [[1, 0.5], [0.5, 1]], 1, 4, 3, 7)
    """
    s0 = vector(S0, "S0")
    if np.any(s0 <= 0):
        raise ValueError("S0 must be positive")
    k = s0.size
    mu, sig = _per_asset(Mu, k, "Mu"), _per_asset(Sigma, k, "Sigma")
    if np.any(sig <= 0):
        raise ValueError("Sigma must be positive")
    L = _correlation(Corr, k)
    T, n, m = _pos(Time, "Time"), _int(NumPaths, "NumPaths"), _int(Steps, "Steps")
    dt = T / m
    _size(n, m * k)
    z = _rng(Seed).standard_normal((n, m, k))
    w = z @ L.T
    logs = np.cumsum((mu - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * w, axis=1)
    return s0 * np.exp(np.concatenate([np.zeros((n, 1, k)), logs], axis=1))


def _heston_core(rng, S0, V0, mu, kappa, theta, xi, rho, T, m, n, sampling):
    dt = T / m
    z = _draw(rng, n, 2 * m, sampling)
    z1, z2 = z[:, :m], z[:, m:]
    lnS = np.empty((n, m + 1))
    v = np.empty((n, m + 1))
    lnS[:, 0], v[:, 0] = np.log(S0), V0
    for i in range(m):
        vp = np.maximum(v[:, i], 0.0)
        sq = np.sqrt(vp * dt)
        w = rho * z1[:, i] + np.sqrt(1 - rho * rho) * z2[:, i]
        lnS[:, i + 1] = lnS[:, i] + (mu - 0.5 * vp) * dt + sq * w
        v[:, i + 1] = v[:, i] + kappa * (theta - vp) * dt + xi * sq * z1[:, i]
    return np.exp(lnS), np.maximum(v, 0.0)


def _heston_args(V0, Kappa, Theta, Xi, Rho):
    rho = scalar(Rho, "Rho")
    if not -1 <= rho <= 1:
        raise ValueError("Rho must lie in [-1, 1]")
    return _nonneg(V0, "V0"), _pos(Kappa, "Kappa"), _pos(Theta, "Theta"), _pos(Xi, "Xi"), rho


def mcHestonPaths(S0, V0, Mu, Kappa, Theta, Xi, Rho, Time, Steps, NumPaths, Seed=None):
    """Heston stochastic-volatility paths by full-truncation Euler stepping; returns a dict with S and V matrices.

    V0 is the initial variance, Kappa the mean-reversion speed, Theta the long-run variance, Xi the volatility of
    variance and Rho the correlation between the asset and variance shocks.

    Example: mcHestonPaths(100, 0.04, 0.05, 2, 0.04, 0.3, -0.7, 1, 50, 4, 1)
    """
    s0, mu, T = _pos(S0, "S0"), scalar(Mu, "Mu"), _pos(Time, "Time")
    v0, ka, th, xi, rho = _heston_args(V0, Kappa, Theta, Xi, Rho)
    S, V = _heston_core(_rng(Seed), s0, v0, mu, ka, th, xi, rho, T, _int(Steps, "Steps"),
                        _int(NumPaths, "NumPaths"), "pseudo")
    return {"S": S, "V": V}


def mcMertonPaths(S0, Mu, Sigma, Lambda, JumpMean, JumpStd, Time, Steps, NumPaths, Seed=None):
    """Merton jump-diffusion paths: GBM plus Poisson jumps whose log size is normal (JumpMean, JumpStd).

    Lambda is the jump intensity per year; the drift is compensated so that the expected price grows at Mu.

    Example: mcMertonPaths(100, 0.05, 0.2, 0.8, -0.1, 0.15, 1, 12, 5, 3)
    """
    s0, mu, sig, T = _pos(S0, "S0"), scalar(Mu, "Mu"), _pos(Sigma, "Sigma"), _pos(Time, "Time")
    lam, jm, js = _nonneg(Lambda, "Lambda"), scalar(JumpMean, "JumpMean"), _nonneg(JumpStd, "JumpStd")
    n, m = _int(NumPaths, "NumPaths"), _int(Steps, "Steps")
    _size(n, m)
    rng = _rng(Seed)
    dt = T / m
    comp = np.exp(jm + 0.5 * js * js) - 1
    counts = rng.poisson(lam * dt, size=(n, m))
    jumps = counts * jm + js * np.sqrt(counts) * rng.standard_normal((n, m))
    diff = (mu - 0.5 * sig * sig - lam * comp) * dt + sig * np.sqrt(dt) * rng.standard_normal((n, m))
    return s0 * np.exp(np.hstack([np.zeros((n, 1)), np.cumsum(diff + jumps, axis=1)]))


def mcVasicekPaths(R0, Kappa, Theta, Sigma, Time, Steps, NumPaths, Seed=None):
    """Vasicek short-rate paths dr = Kappa (Theta - r) dt + Sigma dW, sampled exactly (Ornstein-Uhlenbeck).

    Example: mcVasicekPaths(0.03, 0.8, 0.05, 0.01, 5, 20, 4, 11)
    """
    r0, ka, th, sg = scalar(R0, "R0"), _pos(Kappa, "Kappa"), scalar(Theta, "Theta"), _pos(Sigma, "Sigma")
    T, m, n = _pos(Time, "Time"), _int(Steps, "Steps"), _int(NumPaths, "NumPaths")
    _size(n, m)
    dt = T / m
    e = np.exp(-ka * dt)
    sd = sg * np.sqrt((1 - e * e) / (2 * ka))
    z = _rng(Seed).standard_normal((n, m))
    out = np.empty((n, m + 1))
    out[:, 0] = r0
    for i in range(m):
        out[:, i + 1] = th + (out[:, i] - th) * e + sd * z[:, i]
    return out


def mcCirPaths(R0, Kappa, Theta, Sigma, Time, Steps, NumPaths, Seed=None):
    """Cox-Ingersoll-Ross short-rate paths dr = Kappa (Theta - r) dt + Sigma sqrt(r) dW, exact noncentral chi-square.

    R0 and Theta must be positive; rates stay nonnegative for any parameters.

    Example: mcCirPaths(0.03, 0.8, 0.05, 0.1, 5, 20, 4, 11)
    """
    r0, ka, th, sg = _pos(R0, "R0"), _pos(Kappa, "Kappa"), _pos(Theta, "Theta"), _pos(Sigma, "Sigma")
    T, m, n = _pos(Time, "Time"), _int(Steps, "Steps"), _int(NumPaths, "NumPaths")
    _size(n, m)
    rng = _rng(Seed)
    dt = T / m
    e = np.exp(-ka * dt)
    df = 4 * ka * th / sg ** 2
    c = sg ** 2 * (1 - e) / (4 * ka)
    out = np.empty((n, m + 1))
    out[:, 0] = r0
    for i in range(m):
        out[:, i + 1] = c * rng.noncentral_chisquare(df, np.maximum(out[:, i] * e / c, 1e-300))
    return out


def mcHullWhitePaths(R0, Kappa, Sigma, Time, Steps, NumPaths, Seed=None):
    """Hull-White (extended Vasicek) short-rate paths fitted to a flat initial forward rate R0, sampled exactly.

    dr = (Phi(t) - Kappa r) dt + Sigma dW with Phi chosen so that the initial forward curve equals R0.

    Example: mcHullWhitePaths(0.03, 0.1, 0.01, 5, 20, 4, 5)
    """
    r0, ka, sg = scalar(R0, "R0"), _pos(Kappa, "Kappa"), _pos(Sigma, "Sigma")
    T, m, n = _pos(Time, "Time"), _int(Steps, "Steps"), _int(NumPaths, "NumPaths")
    _size(n, m)
    dt = T / m
    t = np.arange(m + 1) * dt
    alpha = r0 + sg ** 2 / (2 * ka ** 2) * (1 - np.exp(-ka * t)) ** 2
    e = np.exp(-ka * dt)
    sd = sg * np.sqrt((1 - e * e) / (2 * ka))
    z = _rng(Seed).standard_normal((n, m))
    x = np.zeros((n, m + 1))
    for i in range(m):
        x[:, i + 1] = x[:, i] * e + sd * z[:, i]
    return alpha + x


def mcCevPaths(S0, Mu, Sigma, Beta, Time, Steps, NumPaths, Seed=None):
    """Constant-elasticity-of-variance paths dS = Mu S dt + Sigma S^Beta dW by Euler stepping with absorption at 0.

    Sigma is the volatility scale at S = 1, so the local volatility is Sigma S^(Beta-1); Beta = 1 gives GBM.

    Example: mcCevPaths(100, 0.03, 2.0, 0.5, 1, 50, 4, 9)
    """
    s0, mu, sg, beta = _pos(S0, "S0"), scalar(Mu, "Mu"), _pos(Sigma, "Sigma"), scalar(Beta, "Beta")
    T, m, n = _pos(Time, "Time"), _int(Steps, "Steps"), _int(NumPaths, "NumPaths")
    _size(n, m)
    dt = T / m
    z = _rng(Seed).standard_normal((n, m))
    out = np.empty((n, m + 1))
    out[:, 0] = s0
    for i in range(m):
        s = out[:, i]
        out[:, i + 1] = np.maximum(s + mu * s * dt + sg * np.power(s, beta) * np.sqrt(dt) * z[:, i], 0.0)
    return out


def mcBrownianBridge(Time, Steps, NumPaths, Seed=None, Sampling="pseudo"):
    """Standard Brownian motion paths built by Brownian-bridge (bisection) ordering of the normal draws.

    The first draw fixes the end point, later ones fill in midpoints; combined with Sampling 'sobol' this puts the
    best low-discrepancy coordinates on the dominant features of the path. Returns (paths, steps+1).

    Example: mcBrownianBridge(1, 8, 4, 2, "sobol")
    """
    T, m, n = _pos(Time, "Time"), _int(Steps, "Steps"), _int(NumPaths, "NumPaths")
    z = _draw(_rng(Seed), n, m, Sampling)
    t = np.arange(m + 1) * (T / m)
    W = np.zeros((n, m + 1))
    W[:, m] = np.sqrt(T) * z[:, 0]
    queue, k = [(0, m)], 1
    while queue:
        left, right = queue.pop(0)
        if right - left < 2:
            continue
        mid = (left + right) // 2
        wl, wr = (right - mid) / (right - left), (mid - left) / (right - left)
        sd = np.sqrt((t[mid] - t[left]) * (t[right] - t[mid]) / (t[right] - t[left]))
        W[:, mid] = wl * W[:, left] + wr * W[:, right] + sd * z[:, k]
        k += 1
        queue += [(left, mid), (mid, right)]
    return W


# ----------------------------------------------------------------------- quasi-random sequences and estimators

def mcSobolPoints(Dim, NumPoints, Seed=None, Scramble=True):
    """Sobol low-discrepancy points in the unit cube, shape (NumPoints, Dim); a power of two for NumPoints is best.

    Without Scramble the sequence starts at the origin and ignores Seed.

    Example: mcSobolPoints(2, 8, 1)
    """
    d, n = _int(Dim, "Dim", 1, 21201), _int(NumPoints, "NumPoints")
    _size(n, d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return qmc.Sobol(d, scramble=bool(Scramble), seed=_rng(Seed)).random(n)


def mcHaltonPoints(Dim, NumPoints, Seed=None, Scramble=True):
    """Halton low-discrepancy points in the unit cube, shape (NumPoints, Dim), optionally randomized.

    Without Scramble the first point is the origin and column j uses the j-th prime base.

    Example: mcHaltonPoints(3, 8, 1)
    """
    d, n = _int(Dim, "Dim", 1, 100), _int(NumPoints, "NumPoints")
    _size(n, d)
    return qmc.Halton(d, scramble=bool(Scramble), seed=_rng(Seed)).random(n)


def mcEstimate(Samples, Confidence=0.95):
    """Monte-Carlo mean of samples with standard error and a normal confidence interval.

    Example: mcEstimate([1.2, 0.8, 1.1, 0.9, 1.0, 1.3, 0.7], 0.95)
    """
    return _summary(vector(Samples, "Samples", 2), _conf(Confidence), "Mean")


def mcAntitheticEstimate(Samples, AntitheticSamples, Confidence=0.95):
    """Antithetic-variates estimate: average each sample with its mirrored partner, then the mean and error.

    Also reports the correlation between the pairs (negative values mean variance reduction).

    Example: mcAntitheticEstimate([1.2, 0.8, 1.1], [0.7, 1.3, 0.8])
    """
    a, b = vector(Samples, "Samples", 2), vector(AntitheticSamples, "AntitheticSamples", 2)
    if a.size != b.size:
        raise ValueError("Samples and AntitheticSamples must have the same length")
    out = _summary((a + b) / 2, _conf(Confidence), "Mean")
    out["PairCorrelation"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    return out


def mcControlVariate(Samples, Controls, ControlMean, Confidence=0.95):
    """Control-variate estimate: regress samples on controls with known mean and correct the sample mean.

    Controls is a vector or a samples-by-controls matrix, ControlMean the exact expectation of each control.
    Returns the adjusted mean, standard error, the coefficients Beta and the variance-reduction factor.

    Example: mcControlVariate([1.1, 0.9, 1.4, 0.7, 1.0], [1.0, 0.8, 1.3, 0.6, 1.1], 0.9)
    """
    y = vector(Samples, "Samples", 3)
    x = matrix(Controls, "Controls", y.size)
    if x.shape[0] != y.size:
        raise ValueError("Controls must have one row per sample")
    cm = vector(ControlMean, "ControlMean")
    if cm.size != x.shape[1]:
        raise ValueError("ControlMean must have one entry per control")
    xc = x - x.mean(axis=0)
    beta, *_ = np.linalg.lstsq(xc, y - y.mean(), rcond=None)
    adjusted = y - (x - cm) @ beta
    out = _summary(adjusted, _conf(Confidence), "Mean")
    out["Beta"] = beta
    out["VarianceReduction"] = float(y.var(ddof=1) / max(adjusted.var(ddof=1), 1e-300))
    return out


def mcDiscountFromRates(RatePaths, Time):
    """Zero-coupon bond price (and standard error) from simulated short-rate paths with trapezoid integration.

    RatePaths has one path per row including the start value; Time is the horizon.

    Example: mcDiscountFromRates(mcVasicekPaths(0.03, 0.8, 0.05, 0.01, 5, 50, 2000, 1), 5)
    """
    r = matrix(RatePaths, "RatePaths", 1, 2)
    T = _pos(Time, "Time")
    dt = T / (r.shape[1] - 1)
    integral = dt * (r.sum(axis=1) - 0.5 * (r[:, 0] + r[:, -1]))
    out = _summary(np.exp(-integral), 0.95, "Price")
    out["Yield"] = float(-np.log(out["Price"]) / T)
    return out


# ------------------------------------------------------------------------------------ option pricing by simulation

def mcEuropean(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, NumPaths=100000, Seed=None,
               Sampling="antithetic", ControlVariate=False, Confidence=0.95):
    """Monte-Carlo price of a European option under GBM with standard error and confidence interval.

    Sampling is 'pseudo', 'antithetic' or 'sobol'. ControlVariate=True uses the discounted terminal price, whose
    expectation is known, as control variate.

    Example: mcEuropean(100, 105, 0.05, 1, 0.2, "call", 0.01, 20000, 1)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    n = _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    z = _draw(_rng(Seed), n, 1, Sampling)[:, 0]
    st = _terminal(s0, r, q, sig, T, z)
    pay = np.exp(-r * T) * np.maximum(sign * (st - k), 0.0)
    if ControlVariate:
        ctrl = np.exp(-r * T) * st
        cov = np.cov(pay, ctrl)
        beta = cov[0, 1] / cov[1, 1]
        pay = pay - beta * (ctrl - s0 * np.exp(-q * T))
    return _summary(_collapse(pay, Sampling), conf)


def mcEuropeanIS(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, NumPaths=100000, Seed=None,
                 Shift=None, Confidence=0.95):
    """European option price by importance sampling: the normal draw is shifted toward the exercise region.

    Shift defaults to the move that centres the terminal price on the strike when the option is out of the money
    and to 0 otherwise; the likelihood ratio keeps the estimate unbiased. Useful for deep out-of-the-money options.

    Example: mcEuropeanIS(100, 160, 0.03, 1, 0.2, "call", 0, 20000, 1)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    n = _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    center = (np.log(k / s0) - (r - q - 0.5 * sig * sig) * T) / (sig * np.sqrt(T))
    if Shift is None:
        theta = center if sign * center > 0 else 0.0
    else:
        theta = scalar(Shift, "Shift")
    y = theta + _rng(Seed).standard_normal(n)
    weight = np.exp(-theta * y + 0.5 * theta * theta)
    pay = np.exp(-r * T) * np.maximum(sign * (_terminal(s0, r, q, sig, T, y) - k), 0.0) * weight
    out = _summary(pay, conf)
    out["Shift"] = float(theta)
    return out


def mcGreeks(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, Method="pathwise",
             NumPaths=100000, Seed=None):
    """Delta, Vega (and Gamma) of a European option by simulation with standard errors.

    Method 'pathwise' differentiates the payoff (Delta, Vega), 'lr' uses the likelihood-ratio weights (Delta,
    Gamma, Vega) and 'bump' bumps the inputs with common random numbers (Delta, Gamma, Vega). Vega is per unit of
    volatility.

    Example: mcGreeks(100, 100, 0.05, 1, 0.2, "call", 0, "lr", 50000, 3)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    method = choice(Method, ("pathwise", "lr", "bump"), "Method")
    n = _int(NumPaths, "NumPaths", 2)
    z = _rng(Seed).standard_normal(n)
    disc, rt = np.exp(-r * T), np.sqrt(T)
    st = _terminal(s0, r, q, sig, T, z)
    pay = disc * np.maximum(sign * (st - k), 0.0)
    itm = (sign * (st - k) > 0).astype(float)
    samples = {}
    if method == "pathwise":
        samples["Delta"] = disc * itm * sign * st / s0
        samples["Vega"] = disc * itm * sign * st * (rt * z - sig * T)
    elif method == "lr":
        samples["Delta"] = pay * z / (s0 * sig * rt)
        samples["Gamma"] = pay * ((z * z - 1) / (s0 * s0 * sig * sig * T) - z / (s0 * s0 * sig * rt))
        samples["Vega"] = pay * ((z * z - 1) / sig - z * rt)
    else:
        def value(s, v):
            return disc * np.maximum(sign * (_terminal(s, r, q, v, T, z) - k), 0.0)
        hs, hv = 0.01 * s0, min(0.01, 0.5 * sig)
        up, down = value(s0 + hs, sig), value(s0 - hs, sig)
        samples["Delta"] = (up - down) / (2 * hs)
        samples["Gamma"] = (up - 2 * pay + down) / hs ** 2
        samples["Vega"] = (value(s0, sig + hv) - value(s0, sig - hv)) / (2 * hv)
    out = {}
    for name, s in samples.items():
        out[name] = float(s.mean())
        out[name + "StdErr"] = float(s.std(ddof=1) / np.sqrt(n))
    return out


def mcDigital(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, Payout=1, NumPaths=100000,
              Seed=None, Sampling="antithetic", Confidence=0.95):
    """Cash-or-nothing digital option: price by simulation plus the likelihood-ratio Delta.

    The option pays Payout when the terminal price is above (call) or below (put) the strike.

    Example: mcDigital(100, 100, 0.05, 1, 0.2, "call", 0, 1, 20000, 4)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign, pay_amt = float(option_sign(OptSpec)), scalar(Payout, "Payout")
    n = _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    z = _draw(_rng(Seed), n, 1, Sampling)[:, 0]
    pay = np.exp(-r * T) * pay_amt * (sign * (_terminal(s0, r, q, sig, T, z) - k) > 0)
    out = _summary(_collapse(pay, Sampling), conf)
    delta = _collapse(pay * z / (s0 * sig * np.sqrt(T)), Sampling)
    out["Delta"] = float(delta.mean())
    out["DeltaStdErr"] = float(delta.std(ddof=1) / np.sqrt(delta.size))
    return out


def _geo_asian(s0, k, r, T, sig, q, n, sign):
    m = np.log(s0) + (r - q - 0.5 * sig * sig) * T * (n + 1) / (2 * n)
    v = sig * sig * T * (n + 1) * (2 * n + 1) / (6 * n * n)
    sd = np.sqrt(v)
    d1 = (m - np.log(k) + v) / sd
    d2 = d1 - sd
    return np.exp(-r * T) * sign * (np.exp(m + 0.5 * v) * norm.cdf(sign * d1) - k * norm.cdf(sign * d2))


def mcGeometricAsianExact(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, Fixings=12):
    """Closed-form value of a discretely sampled geometric-average Asian option with fixed strike.

    Fixings equally spaced observation dates at Time/Fixings, 2 Time/Fixings, ..., Time.

    Example: mcGeometricAsianExact(100, 100, 0.05, 1, 0.2, "call", 0, 12)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    return float(_geo_asian(s0, k, r, T, sig, q, _int(Fixings, "Fixings"), float(option_sign(OptSpec))))


def mcAsian(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, Averaging="arithmetic", Fixings=12,
            NumPaths=100000, Seed=None, Sampling="antithetic", ControlVariate=True, Confidence=0.95):
    """Fixed-strike Asian option by simulation, with arithmetic or geometric averaging over equally spaced fixings.

    For arithmetic averaging ControlVariate=True uses the geometric-average payoff, whose price is known in
    closed form, which typically cuts the standard error by an order of magnitude.

    Example: mcAsian(100, 100, 0.05, 1, 0.2, "call", 0, "arithmetic", 12, 20000, 5)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    avg = choice(Averaging, ("arithmetic", "geometric"), "Averaging")
    m, n = _int(Fixings, "Fixings"), _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    z = _draw(_rng(Seed), n, m, Sampling)
    dt = T / m
    S = s0 * np.exp(np.cumsum((r - q - 0.5 * sig * sig) * dt + sig * np.sqrt(dt) * z, axis=1))
    disc = np.exp(-r * T)
    geo = disc * np.maximum(sign * (np.exp(np.log(S).mean(axis=1)) - k), 0.0)
    if avg == "geometric":
        pay = geo
    else:
        pay = disc * np.maximum(sign * (S.mean(axis=1) - k), 0.0)
        if ControlVariate:
            cov = np.cov(pay, geo)
            beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
            pay = pay - beta * (geo - _geo_asian(s0, k, r, T, sig, q, m, sign))
    return _summary(_collapse(pay, Sampling), conf)


def mcBarrier(S0, Strike, Rate, Time, Volatility, OptSpec, BarrierSpec, Barrier, DividendYield=0, Steps=20,
              NumPaths=100000, Seed=None, BridgeCorrection=True, Confidence=0.95):
    """Single-barrier option by simulation; BarrierSpec is 'DownIn', 'UpIn', 'DownOut' or 'UpOut' (no rebate).

    With BridgeCorrection=True the barrier crossing between the Steps monitoring dates is sampled from the
    Brownian bridge, which makes the estimate unbiased for continuous monitoring; without it only the dates are
    checked (discrete monitoring).

    Example: mcBarrier(100, 95, 0.05, 1, 0.25, "call", "DownOut", 85, 0.01, 20, 20000, 6)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    kind = choice(BarrierSpec, ("DownIn", "UpIn", "DownOut", "UpOut"), "BarrierSpec")
    h = _pos(Barrier, "Barrier")
    m, n = _int(Steps, "Steps"), _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    _size(n, m)
    rng = _rng(Seed)
    dt = T / m
    down = kind.startswith("Down")
    x = np.hstack([np.zeros((n, 1)), np.cumsum((r - q - 0.5 * sig * sig) * dt
                                               + sig * np.sqrt(dt) * rng.standard_normal((n, m)), axis=1)])
    x += np.log(s0)
    b = np.log(h)
    d = (x - b) if down else (b - x)           # positive on the safe side
    hit = np.any(d <= 0, axis=1)
    if BridgeCorrection:
        safe = d > 0
        both = safe[:, :-1] & safe[:, 1:]
        prob = np.exp(-2 * np.where(both, d[:, :-1] * d[:, 1:], 0.0) / (sig * sig * dt))
        crossed = both & (rng.random((n, m)) < prob)
        hit = hit | np.any(crossed, axis=1)
    vanilla = np.exp(-r * T) * np.maximum(sign * (np.exp(x[:, -1]) - k), 0.0)
    pay = vanilla * (hit if kind.endswith("In") else ~hit)
    return _summary(pay, conf)


def mcLookback(S0, Rate, Time, Volatility, OptSpec="call", DividendYield=0, Strike=None, Steps=20, NumPaths=100000,
               Seed=None, Continuous=True, Confidence=0.95):
    """Lookback option by simulation: floating strike (default) or fixed Strike.

    Floating: the call pays S_T minus the minimum, the put the maximum minus S_T. Fixed: the call pays
    max(maximum - Strike, 0), the put max(Strike - minimum, 0). With Continuous=True the extremum of every step
    is drawn from the Brownian bridge (continuous monitoring, unbiased), otherwise only the dates count.

    Example: mcLookback(100, 0.06, 0.5, 0.3, "call", 0.02, None, 20, 20000, 8)
    """
    s0, _, r, T, sig, q = _market(S0, 1, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    fixed = None if Strike is None else _pos(Strike, "Strike")
    m, n = _int(Steps, "Steps"), _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    _size(n, m)
    rng = _rng(Seed)
    dt = T / m
    x = np.hstack([np.zeros((n, 1)), np.cumsum((r - q - 0.5 * sig * sig) * dt
                                               + sig * np.sqrt(dt) * rng.standard_normal((n, m)), axis=1)])
    if Continuous:
        u = rng.random((n, m))
        root = np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 - 2 * sig * sig * dt * np.log(u))
        lo = (0.5 * (x[:, 1:] + x[:, :-1] - root)).min(axis=1)
        hi = (0.5 * (x[:, 1:] + x[:, :-1] + root)).max(axis=1)
        lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)
    else:
        lo, hi = x.min(axis=1), x.max(axis=1)
    smin, smax, st = s0 * np.exp(lo), s0 * np.exp(hi), s0 * np.exp(x[:, -1])
    if fixed is None:
        pay = (st - smin) if sign > 0 else (smax - st)
    else:
        pay = np.maximum(smax - fixed, 0.0) if sign > 0 else np.maximum(fixed - smin, 0.0)
    return _summary(np.exp(-r * T) * pay, conf)


def mcBasket(S0, Weights, Strike, Rate, Time, Volatility, Corr, OptSpec="call", DividendYield=0, NumPaths=100000,
             Seed=None, Sampling="antithetic", Confidence=0.95):
    """European option on a weighted basket sum(Weights * S_T) of correlated GBM assets (weights may be negative).

    S0, Weights, Volatility and DividendYield are vectors (the last two may be scalars). A basket with weights
    [1, -1] and strike 0 is an exchange (spread) option.

    Example: mcBasket([100, 95], [0.5, 0.5], 95, 0.04, 1, [0.2, 0.3], [[1, 0.4], [0.4, 1]], "call", 0, 20000, 2)
    """
    s0 = vector(S0, "S0")
    if np.any(s0 <= 0):
        raise ValueError("S0 must be positive")
    k = s0.size
    w = _per_asset(Weights, k, "Weights")
    sig, q = _per_asset(Volatility, k, "Volatility"), _per_asset(DividendYield, k, "DividendYield")
    if np.any(sig <= 0):
        raise ValueError("Volatility must be positive")
    L = _correlation(Corr, q.size)
    strike, r, T = scalar(Strike, "Strike"), scalar(Rate, "Rate"), _pos(Time, "Time")
    sign = float(option_sign(OptSpec))
    n = _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    z = _draw(_rng(Seed), n, k, Sampling) @ L.T
    st = s0 * np.exp((r - q - 0.5 * sig ** 2) * T + sig * np.sqrt(T) * z)
    pay = np.exp(-r * T) * np.maximum(sign * (st @ w - strike), 0.0)
    return _summary(_collapse(pay, Sampling), conf)


def mcHestonPrice(S0, Strike, Rate, Time, V0, Kappa, Theta, Xi, Rho, OptSpec="call", DividendYield=0, Steps=100,
                  NumPaths=100000, Seed=None, Sampling="antithetic", Confidence=0.95):
    """European option under Heston stochastic volatility priced by full-truncation Euler simulation.

    The result carries a discretization bias of order 1/Steps in addition to the standard error.

    Example: mcHestonPrice(100, 100, 0.03, 1, 0.04, 2, 0.04, 0.4, -0.6, "call", 0, 50, 20000, 7)
    """
    s0, k, r, T = _pos(S0, "S0"), _pos(Strike, "Strike"), scalar(Rate, "Rate"), _pos(Time, "Time")
    q, sign = scalar(DividendYield, "DividendYield"), float(option_sign(OptSpec))
    v0, ka, th, xi, rho = _heston_args(V0, Kappa, Theta, Xi, Rho)
    m, n = _int(Steps, "Steps"), _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    S, _ = _heston_core(_rng(Seed), s0, v0, r - q, ka, th, xi, rho, T, m, n, Sampling)
    pay = np.exp(-r * T) * np.maximum(sign * (S[:, -1] - k), 0.0)
    return _summary(_collapse(pay, Sampling), conf)


def mcMertonPrice(S0, Strike, Rate, Time, Volatility, Lambda, JumpMean, JumpStd, OptSpec="call", DividendYield=0,
                  NumPaths=100000, Seed=None, Sampling="antithetic", Confidence=0.95):
    """European option under Merton jump diffusion, sampling the terminal price exactly (Poisson count of jumps).

    Example: mcMertonPrice(100, 100, 0.05, 1, 0.2, 0.8, -0.1, 0.15, "call", 0, 20000, 3)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    lam, jm, js = _nonneg(Lambda, "Lambda"), scalar(JumpMean, "JumpMean"), _nonneg(JumpStd, "JumpStd")
    sign = float(option_sign(OptSpec))
    n = _int(NumPaths, "NumPaths", 2)
    conf = _conf(Confidence)
    rng = _rng(Seed)
    z = _draw(rng, n, 2, Sampling)
    counts = rng.poisson(lam * T, size=n)
    comp = np.exp(jm + 0.5 * js * js) - 1
    logs = ((r - q - 0.5 * sig * sig - lam * comp) * T + sig * np.sqrt(T) * z[:, 0]
            + counts * jm + js * np.sqrt(counts) * z[:, 1])
    pay = np.exp(-r * T) * np.maximum(sign * (s0 * np.exp(logs) - k), 0.0)
    return _summary(_collapse(pay, Sampling), conf)


def _lsm(s0, k, r, q, sig, T, sign, m, n, degree, rng, ex_steps):
    dt = T / m
    z = _draw(rng, n, m, "antithetic" if n % 2 == 0 else "pseudo")
    S = s0 * np.exp(np.cumsum((r - q - 0.5 * sig * sig) * dt + sig * np.sqrt(dt) * z, axis=1))
    S = np.hstack([np.full((n, 1), s0), S])
    disc = np.exp(-r * dt)
    value = np.maximum(sign * (S[:, -1] - k), 0.0)
    european = np.exp(-r * T) * value
    times, boundary = [T], [k]
    for j in range(m - 1, 0, -1):
        value = value * disc
        if j not in ex_steps:
            continue
        ex = np.maximum(sign * (S[:, j] - k), 0.0)
        itm = np.nonzero(ex > 0)[0]
        if itm.size <= degree + 1:
            continue
        x = S[itm, j] / k
        basis = np.polynomial.polynomial.polyvander(x, degree)
        coef, *_ = np.linalg.lstsq(basis, value[itm], rcond=None)
        go = ex[itm] > basis @ coef
        value[itm[go]] = ex[itm[go]]
        if go.any():
            s_ex = S[itm[go], j]
            times.append(j * dt)
            boundary.append(float(s_ex.max() if sign < 0 else s_ex.min()))
    value = value * disc
    return value, european, np.array(times[::-1]), np.array(boundary[::-1])


def _lsm_inputs(S0, Strike, Rate, Time, Volatility, OptSpec, DividendYield, Steps, NumPaths, Degree, ExerciseTimes):
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    m, n = _int(Steps, "Steps", 2), _int(NumPaths, "NumPaths", 10)
    degree = _int(Degree, "Degree", 1, 8)
    if ExerciseTimes is None:
        ex = set(range(1, m))
    else:
        t = vector(ExerciseTimes, "ExerciseTimes")
        if np.any(t <= 0) or np.any(t > T):
            raise ValueError("ExerciseTimes must lie in (0, Time]")
        ex = {int(np.clip(round(x / T * m), 1, m)) for x in t}
    return s0, k, r, T, sig, q, sign, m, n, degree, ex


def mcAmericanLSM(S0, Strike, Rate, Time, Volatility, OptSpec="put", DividendYield=0, Steps=50, NumPaths=100000,
                  Degree=3, Seed=None, ExerciseTimes=None, Confidence=0.95):
    """American or Bermudan option by least-squares Monte Carlo with a polynomial basis in S/Strike.

    Exercise is allowed on every step (American approximation) or at the given ExerciseTimes (Bermudan, snapped to
    the Steps grid). The estimate is biased slightly low; the European simulation value on the same paths is also
    returned.

    Example: mcAmericanLSM(36, 40, 0.06, 1, 0.2, "put", 0, 50, 20000, 3, 1)
    """
    s0, k, r, T, sig, q, sign, m, n, degree, ex = _lsm_inputs(
        S0, Strike, Rate, Time, Volatility, OptSpec, DividendYield, Steps, NumPaths, Degree, ExerciseTimes)
    conf = _conf(Confidence)
    value, euro, _, _ = _lsm(s0, k, r, q, sig, T, sign, m, n, degree, _rng(Seed), ex)
    immediate = max(sign * (s0 - k), 0.0)
    out = _summary(value, conf)
    if immediate > out["Price"]:
        out.update({"Price": immediate, "StdErr": 0.0, "CILow": immediate, "CIHigh": immediate})
    out["EuropeanValue"] = float(euro.mean())
    out["EarlyExercisePremium"] = out["Price"] - out["EuropeanValue"]
    return out


def mcExerciseBoundary(S0, Strike, Rate, Time, Volatility, OptSpec="put", DividendYield=0, Steps=50, NumPaths=100000,
                       Degree=3, Seed=None):
    """Estimated early-exercise boundary from least-squares Monte Carlo: dict with Times and Boundary.

    For a put the boundary is the highest simulated price at which exercise beat continuation at that date
    (lowest for a call). Dates where no path exercised are omitted; the last date is the strike.

    Example: mcExerciseBoundary(36, 40, 0.06, 1, 0.2, "put", 0, 50, 20000, 3, 1)
    """
    s0, k, r, T, sig, q, sign, m, n, degree, ex = _lsm_inputs(
        S0, Strike, Rate, Time, Volatility, OptSpec, DividendYield, Steps, NumPaths, Degree, None)
    _, _, times, boundary = _lsm(s0, k, r, q, sig, T, sign, m, n, degree, _rng(Seed), ex)
    return {"Times": times, "Boundary": boundary}


def mcConvergence(S0, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0,
                  PathCounts=(1000, 4000, 16000, 64000), Sampling="pseudo", Seed=None):
    """Convergence study for the European Monte-Carlo price against the Black-Scholes value.

    Returns PathCounts, Estimates, StdErr, AbsError and the exact value; each count uses an independent stream.

    Example: mcConvergence(100, 100, 0.05, 1, 0.2, "call", 0, [1000, 4000, 16000], "antithetic", 1)
    """
    s0, k, r, T, sig, q = _market(S0, Strike, Rate, Time, Volatility, DividendYield)
    sign = float(option_sign(OptSpec))
    counts = vector(PathCounts, "PathCounts")
    if np.any(counts < 2) or np.any(counts != np.round(counts)):
        raise ValueError("PathCounts must be integers >= 2")
    from .finance_util_m34 import black_scholes
    exact = float(black_scholes(s0, k, r, T, sig, q, sign))
    seeds = np.random.SeedSequence(None if Seed is None else int(scalar(Seed, "Seed"))).spawn(len(counts))
    est, se = [], []
    for c, child in zip(counts, seeds):
        c = int(c) + (int(c) % 2 if choice(Sampling, _SAMPLING, "Sampling") == "antithetic" else 0)
        z = _draw(np.random.default_rng(child), c, 1, Sampling)[:, 0]
        pay = np.exp(-r * T) * np.maximum(sign * (_terminal(s0, r, q, sig, T, z) - k), 0.0)
        s = _summary(_collapse(pay, Sampling), 0.95)
        est.append(s["Price"])
        se.append(s["StdErr"])
    est = np.array(est)
    return {"PathCounts": counts, "Estimates": est, "StdErr": np.array(se), "AbsError": np.abs(est - exact),
            "Exact": exact}


# ------------------------------------------------------------------------------ simulation-based risk and planning

def mcPortfolioRisk(Values, Mu, Covariance, Horizon=1 / 252, NumScenarios=100000, Seed=None, Alpha=0.95, DoF=None):
    """Value-at-risk and expected shortfall of a linear portfolio from simulated return scenarios.

    Values are the position values, Mu the annual mean returns and Covariance the annual covariance matrix;
    horizon returns are normal (or Student-t with DoF > 2 and the same covariance). Losses are positive numbers.

    Example: mcPortfolioRisk([60000, 40000], [0.06, 0.04], [[0.04, 0.006], [0.006, 0.01]], 0.0397, 50000, 1, 0.99)
    """
    v = vector(Values, "Values")
    k = v.size
    mu = _per_asset(Mu, k, "Mu")
    cov = matrix(Covariance, "Covariance", k, k)
    if cov.shape != (k, k) or not np.allclose(cov, cov.T, atol=1e-12):
        raise ValueError("Covariance must be a symmetric matrix matching Values")
    w, vec = np.linalg.eigh(cov)
    if w.min() < -1e-12:
        raise ValueError("Covariance must be positive semidefinite")
    L = vec * np.sqrt(np.maximum(w, 0))
    h, n, alpha = _pos(Horizon, "Horizon"), _int(NumScenarios, "NumScenarios", 10), scalar(Alpha, "Alpha")
    if not 0 < alpha < 1:
        raise ValueError("Alpha must lie strictly between 0 and 1")
    rng = _rng(Seed)
    _size(n, k)
    z = rng.standard_normal((n, k))
    if DoF is not None:
        nu = scalar(DoF, "DoF")
        if nu <= 2:
            raise ValueError("DoF must exceed 2")
        z = z * np.sqrt((nu - 2) / rng.chisquare(nu, size=(n, 1)))
    pnl = (mu * h + np.sqrt(h) * z @ L.T) @ v
    q = np.quantile(pnl, 1 - alpha)
    tail = pnl[pnl <= q]
    return {"VaR": float(-q), "ES": float(-tail.mean()), "MeanPnL": float(pnl.mean()), "StdPnL": float(pnl.std(ddof=1)),
            "WorstPnL": float(pnl.min())}


def mcRetirement(InitialWealth, AnnualSaving, YearsSaving, AnnualSpending, YearsRetired, Mu, Sigma, NumPaths=20000,
                 Seed=None):
    """Retirement wealth simulation in real terms with log-normal annual returns; reports the success probability.

    Savings are added at the start of each of the first YearsSaving years, then AnnualSpending is withdrawn at the
    start of each of YearsRetired years; wealth grows by exp(Mu - Sigma^2/2 + Sigma Z) each year (Mu is the
    expected arithmetic return). Success means wealth never runs short of a withdrawal.

    Example: mcRetirement(100000, 15000, 25, 40000, 30, 0.05, 0.12, 5000, 1)
    """
    w0, sv, sp = _nonneg(InitialWealth, "InitialWealth"), _nonneg(AnnualSaving, "AnnualSaving"), _nonneg(AnnualSpending, "AnnualSpending")
    ys, yr = _int(YearsSaving, "YearsSaving", 0), _int(YearsRetired, "YearsRetired", 1)
    mu, sig, n = scalar(Mu, "Mu"), _nonneg(Sigma, "Sigma"), _int(NumPaths, "NumPaths", 10)
    years = ys + yr
    _size(n, years)
    z = _rng(Seed).standard_normal((n, years))
    growth = np.exp(mu - 0.5 * sig * sig + sig * z)
    wealth = np.full(n, w0)
    alive = np.ones(n, dtype=bool)
    at_retirement = None
    for y in range(years):
        if y == ys:
            at_retirement = wealth.copy()
        if y < ys:
            wealth = (wealth + sv) * growth[:, y]
        else:
            alive &= wealth >= sp - 1e-9
            wealth = np.maximum(wealth - sp, 0.0) * growth[:, y]
    if at_retirement is None:
        at_retirement = wealth.copy()
    wealth = np.where(alive, wealth, 0.0)
    p = float(alive.mean())
    return {"SuccessProbability": p, "StdErr": float(np.sqrt(p * (1 - p) / n)),
            "RetirementWealthMedian": float(np.median(at_retirement)),
            "TerminalWealthPercentiles": np.percentile(wealth, [5, 25, 50, 75, 95]),
            "TerminalWealthMean": float(wealth.mean())}


def numeric_mc_m39():
    return {
        "Path simulation (M39)": (mcGbmPaths, mcCorrelatedGbmPaths, mcHestonPaths, mcMertonPaths, mcCevPaths,
                                   mcVasicekPaths, mcCirPaths, mcHullWhitePaths, mcBrownianBridge,
                                   mcDiscountFromRates),
        "Quasi-random sequences and estimators (M39)": (mcSobolPoints, mcHaltonPoints, mcEstimate,
                                                         mcAntitheticEstimate, mcControlVariate),
        "Monte-Carlo option pricing (M39)": (mcEuropean, mcEuropeanIS, mcGreeks, mcDigital, mcAsian,
                                              mcGeometricAsianExact, mcBarrier, mcLookback, mcBasket, mcHestonPrice,
                                              mcMertonPrice, mcAmericanLSM, mcExerciseBoundary, mcConvergence),
        "Simulation-based risk and planning (M39)": (mcPortfolioRisk, mcRetirement),
    }
