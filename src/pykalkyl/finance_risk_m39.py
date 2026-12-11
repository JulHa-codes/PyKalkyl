"""Market risk measures, tail-risk estimation, stress tests, performance statistics, factor models and portfolio
construction/rebalancing helpers (M39).

Returns are simple per-period returns; losses (VaR, ES) are reported as positive numbers.
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import ndtr

from .finance_util_m34 import choice, matrix, real, scalar, vector


# ---- shared validation --------------------------------------------------------------------------------------
def _level(value, name="Level"):
    lev = scalar(value, name)
    if not 0 < lev < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return lev


def _pos(value, name):
    x = scalar(value, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _count(value, name, minimum=1):
    x = scalar(value, name)
    if x != int(x) or x < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(x)


def _cov(value, name="Covariance", size=None):
    c = matrix(value, name)
    if c.shape[0] != c.shape[1] or (size is not None and c.shape[0] != size):
        raise ValueError(f"{name} must be a square matrix" + ("" if size is None else f" of size {size}"))
    scale = max(1.0, np.abs(c).max())
    if not np.allclose(c, c.T, atol=1e-10 * scale):
        raise ValueError(f"{name} must be symmetric")
    c = (c + c.T) / 2
    if np.linalg.eigvalsh(c).min() < -1e-10 * scale:
        raise ValueError(f"{name} must be positive semidefinite")
    return c


def _weights(value, name="Weights"):
    return vector(value, name)


def _pair(a, b, na, nb, minimum=2):
    x, y = vector(a, na, minimum), vector(b, nb, minimum)
    if x.size != y.size:
        raise ValueError(f"{na} and {nb} must have the same length")
    return x, y


def _excess(Returns, Market, Rf, minimum=3):
    r, m = _pair(Returns, Market, "Returns", "Market", minimum)
    rf = real(Rf, "Rf").ravel()
    if rf.size == 1:
        rf = np.full(r.size, rf[0])
    if rf.size != r.size:
        raise ValueError("Rf must be a scalar or match Returns in length")
    return r - rf, m - rf


def _ols(y, design):
    """OLS with a given design matrix; returns coefficient statistics."""
    n, k = design.shape
    if n <= k:
        raise ValueError("More observations than regressors are required")
    gram = design.T @ design
    if np.linalg.matrix_rank(gram) < k:
        raise ValueError("The regressors are linearly dependent")
    beta = np.linalg.solve(gram, design.T @ y)
    resid = y - design @ beta
    dof = n - k
    s2 = float(resid @ resid) / dof
    se = np.sqrt(s2 * np.diag(np.linalg.inv(gram)))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / np.where(se > 0, se, 1), 0.0)
    p = 2 * stats.t.sf(np.abs(t), dof)
    return beta, se, t, p, resid, dof


def _r2(y, resid, has_intercept, k_params):
    n = y.size
    sst = float(np.sum((y - y.mean()) ** 2)) if has_intercept else float(y @ y)
    sse = float(resid @ resid)
    r2 = 1 - sse / sst if sst > 0 else 0.0
    kk = k_params - 1 if has_intercept else k_params
    adj = 1 - (1 - r2) * (n - (1 if has_intercept else 0)) / (n - k_params) if n > k_params else r2
    return r2, adj, kk


# ---- VaR and expected shortfall -----------------------------------------------------------------------------
def cornishFisherVaR(Returns, Level=0.95, *, Horizon=1, PortfolioValue=1):
    """Cornish-Fisher (skewness and kurtosis adjusted) value-at-risk of a return sample, a positive loss.

    The normal quantile z is replaced by z + (z^2-1)S/6 + (z^3-3z)K/24 - (2z^3-5z)S^2/36 with the sample skewness S
    and excess kurtosis K. The mean scales with Horizon and the volatility with its square root.

    Example: cornishFisherVaR([0.01, -0.02, 0.005, -0.035, 0.012, -0.001, 0.02, -0.015, 0.003, -0.008], 0.95)
    """
    r, lev = vector(Returns, "Returns", 4), _level(Level)
    h, value = _pos(Horizon, "Horizon"), scalar(PortfolioValue, "PortfolioValue")
    sd = r.std(ddof=1)
    if sd == 0:
        raise ValueError("Returns must not be constant")
    skew, kurt = stats.skew(r), stats.kurtosis(r)
    z = stats.norm.ppf(1 - lev)
    zcf = z + (z * z - 1) * skew / 6 + (z ** 3 - 3 * z) * kurt / 24 - (2 * z ** 3 - 5 * z) * skew ** 2 / 36
    return float(-(r.mean() * h + sd * np.sqrt(h) * zcf) * value)


def ewmaVolatility(Returns, Lambda=0.94):
    """Exponentially weighted (RiskMetrics) volatility forecasts: element t is the forecast for period t+1.

    The variance recursion is s2[t] = Lambda*s2[t-1] + (1-Lambda)*r[t]^2, seeded with the mean squared return of the
    first (up to 10) observations. The output has one more element than Returns; the last one is the next-period
    forecast.

    Example: ewmaVolatility([0.01, -0.02, 0.005, -0.035, 0.012, -0.001], 0.94)
    """
    r, lam = vector(Returns, "Returns", 2), scalar(Lambda, "Lambda")
    if not 0 < lam < 1:
        raise ValueError("Lambda must lie strictly between 0 and 1")
    var = float(np.mean(r[:10] ** 2))
    if var == 0:
        raise ValueError("The returns must not all be zero at the start")
    out = [np.sqrt(var)]
    for x in r:
        var = lam * var + (1 - lam) * x * x
        out.append(np.sqrt(var))
    return np.array(out)


def ewmaVaR(Returns, Level=0.99, Lambda=0.94, *, Horizon=1, PortfolioValue=1):
    """Value-at-risk from the next-period exponentially weighted volatility, assuming normal zero-mean returns.

    VaR = N^-1(Level) * sigma_next * sqrt(Horizon) * PortfolioValue (see ewmaVolatility for the recursion).

    Example: ewmaVaR([0.01, -0.02, 0.005, -0.035, 0.012, -0.001, 0.02, -0.015], 0.99, 0.94, Horizon=10)
    """
    sigma = ewmaVolatility(Returns, Lambda)[-1]
    h = _pos(Horizon, "Horizon")
    return float(stats.norm.ppf(_level(Level)) * sigma * np.sqrt(h) * scalar(PortfolioValue, "PortfolioValue"))


def ewmaCovariance(Returns, Lambda=0.94):
    """Exponentially weighted covariance matrix of zero-mean returns (weights proportional to Lambda^age, summing to 1).

    The most recent row has the largest weight; the result is positive semidefinite.

    Example: ewmaCovariance([[0.01, 0.02], [-0.02, -0.01], [0.005, 0.01], [0.03, 0.025]], 0.9)
    """
    x, lam = matrix(Returns, "Returns", 2, 1), scalar(Lambda, "Lambda")
    if not 0 < lam < 1:
        raise ValueError("Lambda must lie strictly between 0 and 1")
    w = lam ** np.arange(x.shape[0] - 1, -1, -1)
    w = w / w.sum()
    return (x * w[:, None]).T @ x


def scaleVaRHorizon(VaR, Horizon, *, Exponent=0.5):
    """Scale a one-period risk number to a longer horizon: VaR * Horizon^Exponent (0.5 gives square-root-of-time).

    Example: scaleVaRHorizon([1.2, 3.4], 10)
    """
    v = real(VaR, "VaR")
    h = _pos(Horizon, "Horizon")
    return v * h ** scalar(Exponent, "Exponent")


def _tail_scale(distribution, df):
    dist = choice(distribution, ("normal", "t"), "Distribution")
    if dist == "t":
        df = scalar(df, "DF")
        if df <= 2:
            raise ValueError("DF must exceed 2 for a finite variance")
    return dist, df


def parametricPortfolioVaR(Weights, Mean, Covariance, Level=0.95, *, Horizon=1, PortfolioValue=1,
                           Distribution="normal", DF=5):
    """Parametric portfolio value-at-risk and expected shortfall as (VaR, ES), positive losses.

    Portfolio mean w'm*Horizon and volatility sqrt(w'Cw*Horizon) with normal or variance-matched Student-t returns
    (DF > 2). Mean and Covariance are per period.

    Example: parametricPortfolioVaR([0.6, 0.4], [0.001, 0.0005], [[0.0004, 0.0001], [0.0001, 0.0009]], 0.99, Horizon=10)
    """
    w = _weights(Weights)
    mu = vector(Mean, "Mean")
    if mu.size != w.size:
        raise ValueError("Mean must match Weights in length")
    c = _cov(Covariance, "Covariance", w.size)
    lev, h, value = _level(Level), _pos(Horizon, "Horizon"), scalar(PortfolioValue, "PortfolioValue")
    dist, df = _tail_scale(Distribution, DF)
    m, s = float(w @ mu) * h, float(np.sqrt(max(w @ c @ w, 0) * h))
    alpha = 1 - lev
    if dist == "normal":
        z = stats.norm.ppf(alpha)
        var, es = -(m + s * z), -m + s * stats.norm.pdf(z) / alpha
    else:
        scale = s * np.sqrt((df - 2) / df)
        q = stats.t.ppf(alpha, df)
        var = -(m + scale * q)
        es = -m + scale * stats.t.pdf(q, df) * (df + q * q) / ((df - 1) * alpha)
    return float(var * value), float(es * value)


def monteCarloVaR(Weights, Mean, Covariance, Level=0.99, *, NumScenarios=20000, Horizon=1, Seed=0,
                  PortfolioValue=1, Distribution="normal", DF=5):
    """Monte Carlo portfolio value-at-risk and expected shortfall as (VaR, ES), positive losses.

    Simulates multivariate normal or variance-matched Student-t scenarios (numpy default_rng(Seed)) with horizon
    scaling mean*Horizon, covariance*Horizon; VaR is the empirical quantile, ES the mean of the worst (1-Level) tail.

    Example: monteCarloVaR([0.6, 0.4], [0.001, 0.0005], [[0.0004, 0.0001], [0.0001, 0.0009]], 0.99, NumScenarios=5000, Seed=1)
    """
    w, mu = _weights(Weights), vector(Mean, "Mean")
    if mu.size != w.size:
        raise ValueError("Mean must match Weights in length")
    c = _cov(Covariance, "Covariance", w.size)
    lev, h, value = _level(Level), _pos(Horizon, "Horizon"), scalar(PortfolioValue, "PortfolioValue")
    n = _count(NumScenarios, "NumScenarios", 100)
    dist, df = _tail_scale(Distribution, DF)
    vals, vecs = np.linalg.eigh(c * h)
    root = vecs * np.sqrt(np.clip(vals, 0, None))
    rng = np.random.default_rng(int(scalar(Seed, "Seed")))
    z = rng.standard_normal((n, w.size))
    if dist == "t":
        z = z * np.sqrt((df - 2) / df) / np.sqrt(rng.chisquare(df, n) / df)[:, None]
    pnl = (mu * h + z @ root.T) @ w
    order = np.sort(pnl)
    k = max(int(np.ceil((1 - lev) * n)), 1)
    var = -np.quantile(pnl, 1 - lev)
    es = -order[:k].mean()
    return float(var * value), float(es * value)


def gpdFit(Data, Threshold):
    """Maximum-likelihood generalized Pareto fit of the exceedances of Data above Threshold.

    Returns a dict with Shape (xi), Scale (beta), NumExceedances and LogLikelihood for the excesses x - Threshold.

    Example: gpdFit([0.5, 1.2, 0.3, 2.5, 0.9, 4.1, 0.2, 1.7, 3.3, 0.8, 1.1, 6.0, 0.4, 2.2], 1.0)
    """
    x, u = vector(Data, "Data", 5), scalar(Threshold, "Threshold")
    y = x[x > u] - u
    if y.size < 5:
        raise ValueError("At least 5 observations must exceed the Threshold")
    xi, _, beta = stats.genpareto.fit(y, floc=0)
    ll = float(np.sum(stats.genpareto.logpdf(y, xi, loc=0, scale=beta)))
    return {"Shape": float(xi), "Scale": float(beta), "NumExceedances": int(y.size), "LogLikelihood": ll}


def evtRisk(Returns, Level=0.99, *, ThresholdQuantile=0.9, PortfolioValue=1):
    """Peaks-over-threshold value-at-risk and expected shortfall of the loss tail; returns a dict.

    Losses above the ThresholdQuantile loss quantile u are fitted by a generalized Pareto law (Shape xi, Scale beta);
    VaR = u + beta/xi*(((n/Nu)*(1-Level))^-xi - 1) and ES = (VaR + beta - xi*u)/(1-xi). Level must exceed
    ThresholdQuantile and xi must be below 1.

    Example: evtRisk(list(range(-60, 40)) + [-90, -120, -75, -150], 0.99, ThresholdQuantile=0.9)
    """
    r, lev, tq = vector(Returns, "Returns", 20), _level(Level), _level(ThresholdQuantile, "ThresholdQuantile")
    if lev <= tq:
        raise ValueError("Level must exceed ThresholdQuantile")
    losses = -r
    u = float(np.quantile(losses, tq))
    fit = gpdFit(losses, u)
    xi, beta, nu, n = fit["Shape"], fit["Scale"], fit["NumExceedances"], losses.size
    ratio = (n / nu) * (1 - lev)
    var = u + (beta * np.log(1 / ratio) if abs(xi) < 1e-8 else beta / xi * (ratio ** (-xi) - 1))
    if xi >= 1:
        raise ValueError("The fitted tail has no finite mean (Shape >= 1)")
    es = (var + beta - xi * u) / (1 - xi)
    value = scalar(PortfolioValue, "PortfolioValue")
    return {"VaR": float(var * value), "ES": float(es * value), "Threshold": u * value, "Shape": xi,
            "Scale": beta * value, "NumExceedances": nu}


def hillEstimator(Data, K):
    """Hill estimator of the tail index from the K largest positive observations; returns (Alpha, Xi = 1/Alpha).

    Xi = mean(log x_(i)) - log x_(K+1) over the K largest order statistics, so a Pareto tail P(X > x) ~ x^-Alpha.

    Example: hillEstimator([1.2, 1.5, 2.1, 3.4, 1.1, 7.9, 1.3, 2.8, 12.5, 1.7, 1.05, 4.4], 4)
    """
    x, k = vector(Data, "Data", 3), _count(K, "K")
    if np.any(x <= 0):
        raise ValueError("Data must be positive")
    if k >= x.size:
        raise ValueError("K must be smaller than the number of observations")
    top = np.sort(x)[::-1]
    xi = float(np.mean(np.log(top[:k])) - np.log(top[k]))
    if xi <= 0:
        raise ValueError("The top order statistics are all equal; no tail index can be estimated")
    return 1 / xi, xi


def _normal_risk_parts(Weights, Covariance, Level, Mean):
    w = _weights(Weights)
    c = _cov(Covariance, "Covariance", w.size)
    lev = _level(Level)
    mu = np.zeros(w.size) if Mean is None else vector(Mean, "Mean")
    if mu.size != w.size:
        raise ValueError("Mean must match Weights in length")
    sigma = float(np.sqrt(w @ c @ w))
    if sigma == 0:
        raise ValueError("The portfolio has zero variance")
    return w, c, lev, mu, sigma


def componentVaR(Weights, Covariance, Level=0.95, *, Mean=None, PortfolioValue=1):
    """Normal VaR decomposition: returns (Component, Marginal, VaR), the components summing to the VaR.

    Marginal_i = -m_i + z (Cw)_i / sigma_p with z = N^-1(Level); Component_i = w_i * Marginal_i (Euler allocation).
    All are scaled by PortfolioValue.

    Example: componentVaR([0.5, 0.3, 0.2], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], 0.99)
    """
    w, c, lev, mu, sigma = _normal_risk_parts(Weights, Covariance, Level, Mean)
    z, value = stats.norm.ppf(lev), scalar(PortfolioValue, "PortfolioValue")
    marginal = -mu + z * (c @ w) / sigma
    return w * marginal * value, marginal * value, float((-(w @ mu) + z * sigma) * value)


def incrementalVaR(Weights, Covariance, Delta, Level=0.95, *, Mean=None, PortfolioValue=1):
    """Exact change in normal VaR when the position vector Delta is added to Weights: VaR(w + d) - VaR(w).

    Example: incrementalVaR([0.5, 0.3, 0.2], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], [0.05, 0, -0.05])
    """
    w, c, lev, mu, sigma = _normal_risk_parts(Weights, Covariance, Level, Mean)
    d = vector(Delta, "Delta")
    if d.size != w.size:
        raise ValueError("Delta must match Weights in length")
    w2 = w + d
    s2 = float(np.sqrt(max(w2 @ c @ w2, 0)))
    z = stats.norm.ppf(lev)
    before, after = -(w @ mu) + z * sigma, -(w2 @ mu) + z * s2
    return float((after - before) * scalar(PortfolioValue, "PortfolioValue"))


def esContribution(Weights, Covariance, Level=0.975, *, Mean=None, PortfolioValue=1):
    """Normal expected-shortfall decomposition: returns (Contribution, ES) with the contributions summing to the ES.

    ES = -w'm + sigma_p * phi(z)/(1-Level); Contribution_i = w_i (-m_i + (Cw)_i/sigma_p * phi(z)/(1-Level)).

    Example: esContribution([0.5, 0.3, 0.2], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], 0.975)
    """
    w, c, lev, mu, sigma = _normal_risk_parts(Weights, Covariance, Level, Mean)
    k = stats.norm.pdf(stats.norm.ppf(1 - lev)) / (1 - lev)
    value = scalar(PortfolioValue, "PortfolioValue")
    return w * (-mu + (c @ w) / sigma * k) * value, float((-(w @ mu) + sigma * k) * value)


def quantileLoss(Returns, VaR, Level=0.95):
    """Mean pinball (quantile) loss of VaR forecasts, a score for comparing forecasting models (lower is better).

    With tau = 1-Level and forecast quantile f = -VaR the loss is mean((tau - 1[r < f]) * (r - f)). VaR is a scalar
    or one forecast per return.

    Example: quantileLoss([0.01, -0.03, 0.005, -0.05, 0.012, -0.001], 0.03, 0.9)
    """
    r = vector(Returns, "Returns", 1)
    v = real(VaR, "VaR").ravel()
    if v.size == 1:
        v = np.full(r.size, v[0])
    if v.size != r.size:
        raise ValueError("VaR must be a scalar or match Returns in length")
    tau, f = 1 - _level(Level), -v
    return float(np.mean((tau - (r < f)) * (r - f)))


# ---- stress testing and drawdowns ----------------------------------------------------------------------------
def stressTest(Exposures, Shocks):
    """Linear scenario profit and loss: Shocks (scenarios by risk factors) times Exposures (money per unit shock).

    Example: stressTest([1000, 500, -200], [[-0.1, -0.05, 0.1], [0.02, 0.01, 0.0]])
    """
    e = vector(Exposures, "Exposures")
    s = matrix(Shocks, "Shocks")
    if s.shape[1] != e.size:
        raise ValueError("Shocks needs one column per exposure")
    return s @ e


def reverseStressTest(Weights, Covariance, Loss):
    """Most plausible factor shock producing a given portfolio Loss; returns (Shock, MahalanobisDistance).

    Minimizes the Mahalanobis distance s'C^-1 s subject to w's = -Loss, giving s = -Loss * C w / (w'Cw) with
    distance Loss/sqrt(w'Cw). Loss is positive; the shock is in return units.

    Example: reverseStressTest([0.6, 0.4], [[0.04, 0.01], [0.01, 0.09]], 0.2)
    """
    w = _weights(Weights)
    c = _cov(Covariance, "Covariance", w.size)
    loss = _pos(Loss, "Loss")
    var = float(w @ c @ w)
    if var <= 0:
        raise ValueError("The portfolio has zero variance")
    return -loss * (c @ w) / var, loss / np.sqrt(var)


def drawdownSeries(Returns):
    """Drawdown (a nonnegative fraction below the running peak) of the compounded wealth path, one value per return.

    Wealth starts at 1 before the first return.

    Example: drawdownSeries([0.1, -0.05, -0.1, 0.02, 0.2])
    """
    r = vector(Returns, "Returns")
    if np.any(r <= -1):
        raise ValueError("Returns must exceed -1")
    wealth = np.concatenate(([1.0], np.cumprod(1 + r)))
    return (1 - wealth / np.maximum.accumulate(wealth))[1:]


def drawdownTable(Returns, TopN=5):
    """The deepest drawdown episodes as rows [Depth, PeakIndex, TroughIndex, RecoveryIndex, Length].

    Indices are positions in the wealth path (0 is the starting value, k the value after return k); RecoveryIndex is
    0 if the old peak was not regained, otherwise the first index at or above it. Length counts periods from peak
    to recovery (or to the end). Rows are sorted by depth, at most TopN.

    Example: drawdownTable([0.1, -0.05, -0.1, 0.02, 0.2, -0.3, 0.05], 3)
    """
    r, top = vector(Returns, "Returns"), _count(TopN, "TopN")
    if np.any(r <= -1):
        raise ValueError("Returns must exceed -1")
    wealth = np.concatenate(([1.0], np.cumprod(1 + r)))
    episodes, peak, trough, n = [], 0, 0, wealth.size
    for t in range(1, n):
        if wealth[t] >= wealth[peak]:
            if trough > peak and wealth[trough] < wealth[peak]:
                episodes.append((1 - wealth[trough] / wealth[peak], peak, trough, t, t - peak))
            peak = trough = t
        elif wealth[t] < wealth[trough] or trough == peak:
            trough = t
    if trough > peak and wealth[trough] < wealth[peak]:
        episodes.append((1 - wealth[trough] / wealth[peak], peak, trough, 0, n - 1 - peak))
    if not episodes:
        return np.zeros((0, 5))
    episodes.sort(key=lambda e: -e[0])
    return np.array(episodes[:top], dtype=float)


def ulcerIndex(Returns):
    """Ulcer index: root mean square of the drawdown fractions of the compounded wealth path.

    Example: ulcerIndex([0.1, -0.05, -0.1, 0.02, 0.2])
    """
    dd = drawdownSeries(Returns)
    return float(np.sqrt(np.mean(dd ** 2)))


# ---- performance statistics ----------------------------------------------------------------------------------
def sortinoRatio(Returns, MAR=0, *, PeriodsPerYear=1):
    """Sortino ratio: mean excess over the minimum acceptable return MAR divided by the downside deviation.

    Downside deviation = sqrt(mean(min(r - MAR, 0)^2)) over all observations; annualized by sqrt(PeriodsPerYear).

    Example: sortinoRatio([0.02, -0.01, 0.03, -0.02, 0.015, 0.005], 0.0, PeriodsPerYear=12)
    """
    r, mar, p = vector(Returns, "Returns", 2), scalar(MAR, "MAR"), _pos(PeriodsPerYear, "PeriodsPerYear")
    dd = float(np.sqrt(np.mean(np.minimum(r - mar, 0) ** 2)))
    if dd == 0:
        raise ValueError("No observation falls below MAR, the downside deviation is zero")
    return float((r.mean() - mar) / dd * np.sqrt(p))


def omegaRatio(Returns, Threshold=0):
    """Omega ratio: expected gains over Threshold divided by expected shortfalls below it.

    Example: omegaRatio([0.02, -0.01, 0.03, -0.02, 0.015, 0.005], 0.0)
    """
    r, tau = vector(Returns, "Returns"), scalar(Threshold, "Threshold")
    loss = float(np.sum(np.maximum(tau - r, 0)))
    if loss == 0:
        raise ValueError("No observation falls below Threshold, the ratio is unbounded")
    return float(np.sum(np.maximum(r - tau, 0)) / loss)


def annualizeReturns(Returns, PeriodsPerYear=252):
    """Geometric annualized return and annualized volatility as (Return, Volatility).

    Return = prod(1+r)^(P/n) - 1; Volatility = std(r, ddof=1) * sqrt(P).

    Example: annualizeReturns([0.01, -0.02, 0.015, 0.005, -0.01, 0.02], 12)
    """
    r, p = vector(Returns, "Returns", 2), _pos(PeriodsPerYear, "PeriodsPerYear")
    if np.any(r <= -1):
        raise ValueError("Returns must exceed -1")
    return float(np.prod(1 + r) ** (p / r.size) - 1), float(r.std(ddof=1) * np.sqrt(p))


def calmarRatio(Returns, *, PeriodsPerYear=252):
    """Calmar ratio: geometric annualized return divided by the maximum drawdown.

    Example: calmarRatio([0.01, -0.02, 0.015, 0.005, -0.01, 0.02, -0.03, 0.04], PeriodsPerYear=12)
    """
    dd = float(np.max(drawdownSeries(Returns)))
    if dd == 0:
        raise ValueError("The wealth path never falls below its peak, the ratio is unbounded")
    return annualizeReturns(Returns, PeriodsPerYear)[0] / dd


def trackingError(Returns, Benchmark, *, PeriodsPerYear=1):
    """Tracking error: standard deviation (ddof=1) of active returns, times sqrt(PeriodsPerYear).

    Example: trackingError([0.02, -0.01, 0.03, 0.005], [0.015, -0.005, 0.02, 0.01], PeriodsPerYear=12)
    """
    r, b = _pair(Returns, Benchmark, "Returns", "Benchmark")
    return float((r - b).std(ddof=1) * np.sqrt(_pos(PeriodsPerYear, "PeriodsPerYear")))


def captureRatios(Returns, Benchmark):
    """Up and down capture ratios as (Up, Down): geometric mean return in benchmark up (down) periods over the
    benchmark's own geometric mean there.

    Up periods have Benchmark > 0, down periods Benchmark < 0; both must occur.

    Example: captureRatios([0.03, -0.01, 0.02, -0.04, 0.01, -0.02], [0.02, -0.02, 0.025, -0.03, 0.005, -0.015])
    """
    r, b = _pair(Returns, Benchmark, "Returns", "Benchmark")
    if np.any(r <= -1) or np.any(b <= -1):
        raise ValueError("Returns must exceed -1")
    out = []
    for mask in (b > 0, b < 0):
        if not mask.any():
            raise ValueError("Benchmark needs both positive and negative returns")
        k = mask.sum()
        gp = np.prod(1 + r[mask]) ** (1 / k) - 1
        gb = np.prod(1 + b[mask]) ** (1 / k) - 1
        out.append(float(gp / gb))
    return out[0], out[1]


def treynorRatio(Returns, Market, Rf=0, *, PeriodsPerYear=1):
    """Treynor ratio: annualized mean excess return divided by the CAPM beta against Market.

    Rf is a scalar or a per-period series; excess returns are Returns-Rf and Market-Rf.

    Example: treynorRatio([0.02, -0.01, 0.03, 0.005, 0.01], [0.015, -0.01, 0.02, 0.0, 0.012], 0.001, PeriodsPerYear=12)
    """
    y, x = _excess(Returns, Market, Rf)
    p = _pos(PeriodsPerYear, "PeriodsPerYear")
    var = x.var(ddof=1)
    if var == 0:
        raise ValueError("Market returns must not be constant")
    beta = float(np.cov(y, x, ddof=1)[0, 1] / var)
    if beta == 0:
        raise ValueError("The beta is zero, the ratio is undefined")
    return float(y.mean() * p / beta)


def jensenAlpha(Returns, Market, Rf=0, *, PeriodsPerYear=1):
    """Jensen's alpha: regression intercept of excess returns on market excess returns, times PeriodsPerYear.

    Example: jensenAlpha([0.02, -0.01, 0.03, 0.005, 0.01], [0.015, -0.01, 0.02, 0.0, 0.012], 0.001, PeriodsPerYear=12)
    """
    y, x = _excess(Returns, Market, Rf)
    p = _pos(PeriodsPerYear, "PeriodsPerYear")
    if x.var(ddof=1) == 0:
        raise ValueError("Market returns must not be constant")
    beta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    return float((y.mean() - beta * x.mean()) * p)


def modiglianiM2(Returns, Market, Rf=0):
    """Modigliani-Modigliani (M2) measure: the portfolio levered to the market's volatility, as a per-period return.

    M2 = mean(Rf) + Sharpe * std(Market), with Sharpe from the portfolio excess returns.

    Example: modiglianiM2([0.02, -0.01, 0.03, 0.005, 0.01], [0.015, -0.01, 0.02, 0.0, 0.012], 0.001)
    """
    y, x = _excess(Returns, Market, Rf)
    sd = y.std(ddof=1)
    if sd == 0:
        raise ValueError("Returns must not be constant")
    rf = np.asarray(real(Rf, "Rf")).mean()
    return float(rf + y.mean() / sd * vector(Market, "Market", 2).std(ddof=1))


def factorRegression(Returns, Factors, *, Intercept=True):
    """Multi-factor linear regression of Returns on Factors (columns), with full inference; returns a dict.

    Keys: Coefficients (intercept first when Intercept is true), StdErr, TStat, PValue, RSquared, AdjRSquared,
    ResidualStd, FStat, FPValue, Residuals, DegreesOfFreedom.

    Example: factorRegression([0.02, -0.01, 0.03, 0.005, 0.01, 0.0, 0.015], [[0.015, 0.01], [-0.01, 0.0], [0.02, -0.01], [0.0, 0.02], [0.012, 0.0], [0.003, 0.004], [0.01, 0.012]])
    """
    y, f = vector(Returns, "Returns", 3), matrix(Factors, "Factors")
    if f.shape[0] != y.size:
        raise ValueError("Factors needs one row per return")
    has = bool(Intercept)
    design = np.column_stack((np.ones(y.size), f)) if has else f
    beta, se, t, p, resid, dof = _ols(y, design)
    r2, adj, kk = _r2(y, resid, has, design.shape[1])
    fstat = (r2 / kk) / ((1 - r2) / dof) if kk > 0 and r2 < 1 else float(np.finfo(float).max)
    return {"Coefficients": beta, "StdErr": se, "TStat": t, "PValue": p, "RSquared": r2, "AdjRSquared": adj,
            "ResidualStd": float(np.sqrt(resid @ resid / dof)), "FStat": float(fstat),
            "FPValue": float(stats.f.sf(fstat, kk, dof)) if kk > 0 else 1.0, "Residuals": resid,
            "DegreesOfFreedom": dof}


def capmRegression(Returns, Market, Rf=0):
    """CAPM regression of excess returns on market excess returns; returns a dict.

    Keys: Alpha, Beta, AlphaTStat, BetaTStat, AlphaPValue, BetaPValue, RSquared, ResidualStd.

    Example: capmRegression([0.02, -0.01, 0.03, 0.005, 0.01, 0.0, 0.015], [0.015, -0.01, 0.02, 0.0, 0.012, 0.003, 0.01], 0.001)
    """
    y, x = _excess(Returns, Market, Rf)
    fit = factorRegression(y, x)
    c = fit["Coefficients"]
    return {"Alpha": float(c[0]), "Beta": float(c[1]), "AlphaTStat": float(fit["TStat"][0]),
            "BetaTStat": float(fit["TStat"][1]), "AlphaPValue": float(fit["PValue"][0]),
            "BetaPValue": float(fit["PValue"][1]), "RSquared": fit["RSquared"], "ResidualStd": fit["ResidualStd"]}


def rollingBeta(Returns, Market, Window):
    """Rolling beta cov(r, m)/var(m) over windows of Window observations; the output has n-Window+1 elements.

    Example: rollingBeta([0.02, -0.01, 0.03, 0.005, 0.01, 0.0, 0.015], [0.015, -0.01, 0.02, 0.0, 0.012, 0.003, 0.01], 4)
    """
    r, m = _pair(Returns, Market, "Returns", "Market")
    w = _count(Window, "Window", 3)
    if w > r.size:
        raise ValueError("Window must not exceed the number of observations")
    out = []
    for i in range(r.size - w + 1):
        rr, mm = r[i:i + w], m[i:i + w]
        var = mm.var(ddof=1)
        if var == 0:
            raise ValueError("Market returns are constant inside a window")
        out.append(np.cov(rr, mm, ddof=1)[0, 1] / var)
    return np.array(out)


# ---- statistical factor models and covariance estimation -----------------------------------------------------
def pcaFactorModel(Returns, NumFactors):
    """Statistical (principal component) factor model of a returns matrix; returns a dict.

    Keys: Loadings (assets by factors, eigenvector*sqrt(eigenvalue)), FactorReturns (unit-variance scores),
    ExplainedVariance (share per component, all of them), SpecificVariance and ImpliedCovariance (L L' + diag).
    The covariance uses ddof=1; each loading column is signed so its largest entry is positive.

    Example: pcaFactorModel([[0.01, 0.02, 0.015], [-0.02, -0.01, -0.025], [0.005, 0.01, 0.0], [0.03, 0.02, 0.025], [-0.01, 0.0, -0.005], [0.02, 0.01, 0.03]], 1)
    """
    x = matrix(Returns, "Returns", 3, 2)
    k = _count(NumFactors, "NumFactors")
    n, p = x.shape
    if k > p:
        raise ValueError("NumFactors must not exceed the number of assets")
    xc = x - x.mean(axis=0)
    cov = xc.T @ xc / (n - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.clip(vals[order], 0, None), vecs[:, order]
    for j in range(p):
        if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
            vecs[:, j] = -vecs[:, j]
    load = vecs[:, :k] * np.sqrt(vals[:k])
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = xc @ vecs[:, :k] / np.sqrt(np.where(vals[:k] > 0, vals[:k], 1))
    specific = np.clip(np.diag(cov) - np.sum(load ** 2, axis=1), 0, None)
    total = vals.sum()
    return {"Loadings": load, "FactorReturns": scores, "ExplainedVariance": vals / total if total > 0 else vals,
            "SpecificVariance": specific, "ImpliedCovariance": load @ load.T + np.diag(specific)}


def oasShrinkage(Returns):
    """Oracle-approximating shrinkage of the covariance towards a scaled identity; returns (Covariance, Intensity).

    With the maximum-likelihood covariance S (divisor n), p assets and F = tr(S)/p * I, the intensity is
    min(1, ((1-2/p) tr(S^2) + tr(S)^2) / ((n+1-2/p) (tr(S^2) - tr(S)^2/p))).

    Example: oasShrinkage([[0.01, 0.02, -0.01], [0.03, 0.01, 0.02], [-0.01, 0.0, 0.01], [0.02, 0.03, -0.02], [0.0, -0.01, 0.03], [0.015, 0.02, 0.0]])
    """
    x = matrix(Returns, "Returns", 3, 2)
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    tr, tr2 = np.trace(s), np.sum(s * s)
    den = (n + 1 - 2 / p) * (tr2 - tr * tr / p)
    rho = 0.0 if den <= 1e-300 else min(1.0, ((1 - 2 / p) * tr2 + tr * tr) / den)
    return (1 - rho) * s + rho * tr / p * np.eye(p), float(rho)


def denoiseCovariance(Returns):
    """Random-matrix denoised covariance: correlation eigenvalues below the Marchenko-Pastur edge are averaged.

    Returns (Covariance, NumSignal) where NumSignal counts the eigenvalues above the edge (1+sqrt(p/n))^2 of the
    correlation matrix; the noise eigenvalues are replaced by their mean so the trace is preserved.

    Example: denoiseCovariance([[0.01, 0.02, 0.015, 0.0], [-0.02, -0.01, -0.025, 0.01], [0.005, 0.01, 0.0, -0.02], [0.03, 0.02, 0.025, 0.005], [-0.01, 0.0, -0.005, 0.015], [0.02, 0.01, 0.03, -0.01], [0.0, -0.01, 0.005, 0.02], [0.012, 0.015, 0.01, -0.005]])
    """
    x = matrix(Returns, "Returns", 3, 2)
    n, p = x.shape
    cov = np.cov(x, rowvar=False, ddof=1)
    sd = np.sqrt(np.diag(cov))
    if np.any(sd == 0):
        raise ValueError("Returns must not contain a constant column")
    corr = cov / np.outer(sd, sd)
    vals, vecs = np.linalg.eigh(corr)
    edge = (1 + np.sqrt(p / n)) ** 2
    noise = vals <= edge
    cleaned = vals.copy()
    if noise.any():
        cleaned[noise] = vals[noise].mean()
    new = vecs @ np.diag(cleaned) @ vecs.T
    d = np.sqrt(np.diag(new))
    new = new / np.outer(d, d)
    return new * np.outer(sd, sd), int((~noise).sum())


# ---- portfolio construction ---------------------------------------------------------------------------------
def _limits(n, lower, upper):
    lo, hi = real(lower, "LowerBound").ravel(), real(upper, "UpperBound").ravel()
    if lo.size not in (1, n) or hi.size not in (1, n):
        raise ValueError("LowerBound and UpperBound must be scalars or have one value per asset")
    lo, hi = np.broadcast_to(lo, (n,)).copy(), np.broadcast_to(hi, (n,)).copy()
    if np.any(lo > hi) or lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
        raise ValueError("The bounds leave no fully invested portfolio")
    return lo, hi


def _optimize(fun, grad, n, lower, upper, prev, max_turnover, start):
    lo, hi = _limits(n, lower, upper)
    w0 = None
    if (prev is None) != (max_turnover is None):
        raise ValueError("PrevWeights and MaxTurnover must be given together")
    if prev is not None:
        w0 = vector(prev, "PrevWeights")
        if w0.size != n:
            raise ValueError("PrevWeights must have one value per asset")
        cap = scalar(max_turnover, "MaxTurnover")
        if cap < 0:
            raise ValueError("MaxTurnover must be nonnegative")
    x0 = np.clip(start if start is not None else np.full(n, 1 / n), lo, hi)
    if w0 is None:
        res = minimize(fun, x0, jac=grad, bounds=list(zip(lo, hi)), method="SLSQP",
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
                       options={"ftol": 1e-15, "maxiter": 1000})
        w = res.x
    else:
        # variables [w, u] with u >= |w - w0| and sum(u) <= 2 * MaxTurnover (one-way turnover = half the L1 distance)
        cons = [{"type": "eq", "fun": lambda z: z[:n].sum() - 1, "jac": lambda z: np.r_[np.ones(n), np.zeros(n)]},
                {"type": "ineq", "fun": lambda z: z[n:] - (z[:n] - w0),
                 "jac": lambda z: np.hstack((-np.eye(n), np.eye(n)))},
                {"type": "ineq", "fun": lambda z: z[n:] + (z[:n] - w0),
                 "jac": lambda z: np.hstack((np.eye(n), np.eye(n)))},
                {"type": "ineq", "fun": lambda z: 2 * cap - z[n:].sum(),
                 "jac": lambda z: np.r_[np.zeros(n), -np.ones(n)]}]
        z0 = np.r_[np.clip(w0, lo, hi) if abs(np.clip(w0, lo, hi).sum() - 1) < 1e-9 else x0, np.zeros(n)]
        z0[n:] = np.abs(z0[:n] - w0)
        res = minimize(lambda z: fun(z[:n]), z0, jac=lambda z: np.r_[grad(z[:n]), np.zeros(n)], method="SLSQP",
                       bounds=list(zip(lo, hi)) + [(0, None)] * n, constraints=cons,
                       options={"ftol": 1e-15, "maxiter": 1000})
        w = res.x[:n]
        if 0.5 * np.abs(w - w0).sum() > cap + 1e-7:
            raise ValueError("No portfolio satisfies the turnover limit and the bounds")
    if abs(w.sum() - 1) > 1e-6 or np.any(w < lo - 1e-7) or np.any(w > hi + 1e-7):
        raise ValueError("No feasible portfolio found for the constraints")
    return np.clip(w, lo, hi)


def minVariancePortfolio(Covariance, *, LowerBound=0, UpperBound=1, PrevWeights=None, MaxTurnover=None):
    """Minimum-variance fully invested portfolio weights with bounds and an optional one-way turnover limit.

    LowerBound/UpperBound are scalars or per-asset; with PrevWeights and MaxTurnover the one-way turnover
    0.5*sum|w - PrevWeights| is kept at or below MaxTurnover.

    Example: minVariancePortfolio([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], PrevWeights=[0.2, 0.3, 0.5], MaxTurnover=0.1)
    """
    c = _cov(Covariance)
    return _optimize(lambda w: 0.5 * w @ c @ w, lambda w: c @ w, c.shape[0], LowerBound, UpperBound,
                     PrevWeights, MaxTurnover, None)


def meanVariancePortfolio(Mean, Covariance, RiskAversion, *, LowerBound=0, UpperBound=1, PrevWeights=None,
                          MaxTurnover=None):
    """Weights maximizing m'w - RiskAversion/2 * w'Cw for fully invested portfolios with bounds and turnover limit.

    Example: meanVariancePortfolio([0.06, 0.08, 0.11], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], 4)
    """
    mu = vector(Mean, "Mean")
    c = _cov(Covariance, "Covariance", mu.size)
    lam = _pos(RiskAversion, "RiskAversion")
    return _optimize(lambda w: -(mu @ w) + lam / 2 * w @ c @ w, lambda w: -mu + lam * (c @ w), mu.size,
                     LowerBound, UpperBound, PrevWeights, MaxTurnover, None)


def maxDiversificationPortfolio(Covariance, *, LowerBound=0, UpperBound=1):
    """Maximum diversification portfolio: maximizes the ratio of weighted average volatility to portfolio volatility.

    Example: maxDiversificationPortfolio([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    """
    c = _cov(Covariance)
    sig = np.sqrt(np.diag(c))
    if np.any(sig <= 0):
        raise ValueError("Every asset needs a positive variance")

    def fun(w):
        return -(w @ sig) / np.sqrt(max(w @ c @ w, 1e-300))

    def grad(w):
        s = np.sqrt(max(w @ c @ w, 1e-300))
        return -(sig / s - (w @ sig) * (c @ w) / s ** 3)

    n = c.shape[0]
    start = (1 / sig) / np.sum(1 / sig)
    return _optimize(fun, grad, n, LowerBound, UpperBound, None, None, start)


def diversificationRatio(Weights, Covariance):
    """Diversification ratio: weighted average asset volatility divided by portfolio volatility (at least 1 for w >= 0).

    Example: diversificationRatio([0.5, 0.3, 0.2], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    """
    w = _weights(Weights)
    c = _cov(Covariance, "Covariance", w.size)
    var = float(w @ c @ w)
    if var <= 0:
        raise ValueError("The portfolio has zero variance")
    return float(w @ np.sqrt(np.diag(c)) / np.sqrt(var))


def inverseVolatilityWeights(Covariance):
    """Weights proportional to the inverse asset volatilities, summing to one.

    Example: inverseVolatilityWeights([[0.04, 0.01], [0.01, 0.09]])
    """
    c = _cov(Covariance)
    sig = np.sqrt(np.diag(c))
    if np.any(sig <= 0):
        raise ValueError("Every asset needs a positive variance")
    return (1 / sig) / np.sum(1 / sig)


def minTrackingErrorPortfolio(Covariance, BenchmarkWeights, *, LowerBound=0, UpperBound=1, PrevWeights=None,
                              MaxTurnover=None):
    """Fully invested weights minimizing the tracking variance (w-b)'C(w-b) with bounds and optional turnover limit.

    Example: minTrackingErrorPortfolio([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], [0.5, 0.3, 0.2], UpperBound=0.4)
    """
    b = vector(BenchmarkWeights, "BenchmarkWeights")
    c = _cov(Covariance, "Covariance", b.size)
    return _optimize(lambda w: 0.5 * (w - b) @ c @ (w - b), lambda w: c @ (w - b), b.size, LowerBound, UpperBound,
                     PrevWeights, MaxTurnover, b)


def impliedEquilibriumReturns(Covariance, MarketWeights, RiskAversion=2.5):
    """Reverse-optimized equilibrium excess returns: RiskAversion * C * MarketWeights.

    Example: impliedEquilibriumReturns([[0.04, 0.01], [0.01, 0.09]], [0.6, 0.4], 3)
    """
    w = vector(MarketWeights, "MarketWeights")
    c = _cov(Covariance, "Covariance", w.size)
    return _pos(RiskAversion, "RiskAversion") * (c @ w)


def blackLittermanPosterior(Covariance, MarketWeights, P, Q, *, Tau=0.05, RiskAversion=2.5, Omega=None):
    """Black-Litterman posterior expected returns and covariance; returns (Mean, Covariance).

    Prior returns come from impliedEquilibriumReturns; views satisfy P*mu = Q + error with error covariance Omega
    (default diag(P*Tau*C*P')). Mean = Pi + Tau C P' (P Tau C P' + Omega)^-1 (Q - P Pi); the covariance adds the
    estimation uncertainty M = Tau C - Tau C P' (P Tau C P' + Omega)^-1 P Tau C to C.

    Example: blackLittermanPosterior([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], [0.5, 0.3, 0.2], [[1, -1, 0]], [0.03], Tau=0.05)
    """
    w = vector(MarketWeights, "MarketWeights")
    n = w.size
    c = _cov(Covariance, "Covariance", n)
    tau = _pos(Tau, "Tau")
    p = matrix(P, "P")
    if p.shape[1] != n:
        raise ValueError("P needs one column per asset")
    q = vector(Q, "Q")
    if q.size != p.shape[0]:
        raise ValueError("Q needs one entry per view")
    pi = impliedEquilibriumReturns(c, w, RiskAversion)
    tc = tau * c
    if Omega is None:
        om = np.diag(np.diag(p @ tc @ p.T))
    else:
        om = matrix(Omega, "Omega")
        if om.shape != (q.size, q.size):
            raise ValueError("Omega must be views-by-views")
    inner = p @ tc @ p.T + om
    try:
        gain = np.linalg.solve(inner, np.column_stack((q - p @ pi, p @ tc)))
    except np.linalg.LinAlgError:
        raise ValueError("The view covariance is singular; supply a positive Omega") from None
    mean = pi + tc @ p.T @ gain[:, 0]
    m = tc - tc @ p.T @ gain[:, 1:]
    return mean, c + (m + m.T) / 2


def effectiveHoldings(Weights):
    """Effective number of holdings 1/sum(w^2) of normalized absolute weights (n for equal weights).

    Example: effectiveHoldings([0.5, 0.3, 0.2])
    """
    w = np.abs(_weights(Weights))
    if w.sum() == 0:
        raise ValueError("Weights must not all be zero")
    w = w / w.sum()
    return float(1 / np.sum(w ** 2))


def effectiveNumberOfBets(Weights, Covariance):
    """Effective number of uncorrelated bets: exp of the entropy of principal-portfolio variance shares.

    Variance shares are (v_k'w)^2 * eigenvalue_k / w'Cw over the eigenvectors v_k of the covariance matrix.
    With degenerate eigenvalues the principal basis is not unique.

    Example: effectiveNumberOfBets([0.5, 0.3, 0.2], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    """
    w = _weights(Weights)
    c = _cov(Covariance, "Covariance", w.size)
    vals, vecs = np.linalg.eigh(c)
    share = (vecs.T @ w) ** 2 * np.clip(vals, 0, None)
    total = share.sum()
    if total <= 0:
        raise ValueError("The portfolio has zero variance")
    share = share[share > 0] / total
    return float(np.exp(-np.sum(share * np.log(share))))


def brinsonAttribution(PortfolioWeights, BenchmarkWeights, PortfolioReturns, BenchmarkReturns):
    """Single-period Brinson-Hood-Beebower attribution by segment; returns a dict.

    Allocation = (wp-wb)(rb-Rb), Selection = wb(rp-rb), Interaction = (wp-wb)(rp-rb) per segment, with Rb the total
    benchmark return; their sum equals the active return ActiveReturn = Rp - Rb. Weights must each sum to one.

    Example: brinsonAttribution([0.6, 0.4], [0.5, 0.5], [0.08, 0.02], [0.06, 0.03])
    """
    wp, wb = vector(PortfolioWeights, "PortfolioWeights"), vector(BenchmarkWeights, "BenchmarkWeights")
    rp, rb = vector(PortfolioReturns, "PortfolioReturns"), vector(BenchmarkReturns, "BenchmarkReturns")
    if not (wp.size == wb.size == rp.size == rb.size):
        raise ValueError("All inputs must have one entry per segment")
    if abs(wp.sum() - 1) > 1e-8 or abs(wb.sum() - 1) > 1e-8:
        raise ValueError("Weights must sum to one")
    total_b = float(wb @ rb)
    alloc, sel, inter = (wp - wb) * (rb - total_b), wb * (rp - rb), (wp - wb) * (rp - rb)
    return {"Allocation": alloc, "Selection": sel, "Interaction": inter, "ActiveReturn": float(wp @ rp - total_b)}


# ---- rebalancing and trading costs --------------------------------------------------------------------------
def portfolioTurnover(Weights, PrevWeights):
    """One-way turnover 0.5*sum|w - PrevWeights| between two weight vectors.

    Example: portfolioTurnover([0.5, 0.3, 0.2], [0.4, 0.4, 0.2])
    """
    w, p = _pair(Weights, PrevWeights, "Weights", "PrevWeights", 1)
    return float(0.5 * np.abs(w - p).sum())


def rebalanceTrades(Holdings, Prices, TargetWeights, *, Cash=0, RoundToWholeShares=False):
    """Share trades (positive buy, negative sell) moving the holdings to the target weights of total value.

    Total value is the holdings value plus Cash; with RoundToWholeShares the trades are rounded to the nearest
    integer, otherwise they are fractional.

    Example: rebalanceTrades([100, 50, 20], [10, 20, 50], [0.4, 0.4, 0.2], Cash=500)
    """
    h, p, t = vector(Holdings, "Holdings"), vector(Prices, "Prices"), vector(TargetWeights, "TargetWeights")
    if not (h.size == p.size == t.size):
        raise ValueError("Holdings, Prices and TargetWeights must have the same length")
    if np.any(p <= 0):
        raise ValueError("Prices must be positive")
    total = float(h @ p) + scalar(Cash, "Cash")
    trades = t * total / p - h
    return np.round(trades) if RoundToWholeShares else trades


def rebalanceBandCheck(Weights, TargetWeights, Band, *, Relative=False):
    """Flags (1 where the drift from target exceeds the Band) for threshold rebalancing.

    Band is an absolute weight tolerance, or a fraction of the target weight when Relative is true.

    Example: rebalanceBandCheck([0.46, 0.34, 0.20], [0.4, 0.4, 0.2], 0.05)
    """
    w, t = _pair(Weights, TargetWeights, "Weights", "TargetWeights", 1)
    band = _pos(Band, "Band")
    limit = band * np.abs(t) if Relative else band
    return (np.abs(w - t) > limit + 1e-15).astype(int)


def transactionCost(Trades, Prices, *, CommissionRate=0, HalfSpread=0, FixedFee=0, ImpactCoefficient=0,
                    ADV=None, Volatility=None):
    """Per-asset trading cost in money: proportional fees, spread, fixed fee and square-root market impact.

    cost = |q|P (CommissionRate + HalfSpread) + FixedFee [if q != 0] + ImpactCoefficient * sigma * sqrt(|q|/ADV) |q| P,
    with q the share trade, ADV the average daily volume in shares and sigma the daily volatility (needed only for
    the impact term).

    Example: transactionCost([100, -50, 0], [10, 20, 30], CommissionRate=0.001, HalfSpread=0.0005, FixedFee=1)
    """
    q, p = vector(Trades, "Trades"), vector(Prices, "Prices")
    if q.size != p.size:
        raise ValueError("Trades and Prices must have the same length")
    if np.any(p <= 0):
        raise ValueError("Prices must be positive")
    rate, spread, fee, y = (scalar(v, n) for v, n in ((CommissionRate, "CommissionRate"), (HalfSpread, "HalfSpread"),
                                                      (FixedFee, "FixedFee"), (ImpactCoefficient, "ImpactCoefficient")))
    if min(rate, spread, fee, y) < 0:
        raise ValueError("Cost parameters must be nonnegative")
    notional = np.abs(q) * p
    cost = notional * (rate + spread) + fee * (q != 0)
    if y > 0:
        if ADV is None or Volatility is None:
            raise ValueError("ADV and Volatility are required when ImpactCoefficient is positive")
        adv = np.broadcast_to(real(ADV, "ADV").ravel(), q.shape)
        vol = np.broadcast_to(real(Volatility, "Volatility").ravel(), q.shape)
        if np.any(adv <= 0) or np.any(vol < 0):
            raise ValueError("ADV must be positive and Volatility nonnegative")
        cost = cost + y * vol * np.sqrt(np.abs(q) / adv) * notional
    return cost


def rebalanceBacktest(Returns, TargetWeights, *, Frequency=1, CostRate=0):
    """Periodic rebalancing simulation; returns (NetReturns, Turnover) per period.

    The portfolio starts at the target weights. Each period holdings drift with the asset returns; every Frequency
    periods (0 means never rebalance, buy and hold) the portfolio is traded back to target at the end of the
    period, costing CostRate * sum|trade| as a share of wealth. Turnover is the one-way turnover of that trade.

    Example: rebalanceBacktest([[0.02, -0.01], [0.03, 0.01], [-0.02, 0.02], [0.01, -0.03]], [0.5, 0.5], Frequency=2, CostRate=0.001)
    """
    r = matrix(Returns, "Returns", 1, 1)
    t = vector(TargetWeights, "TargetWeights")
    if t.size != r.shape[1]:
        raise ValueError("TargetWeights needs one entry per Returns column")
    freq = _count(Frequency, "Frequency", 0)
    cost = scalar(CostRate, "CostRate")
    if cost < 0:
        raise ValueError("CostRate must be nonnegative")
    if np.any(r <= -1):
        raise ValueError("Returns must exceed -1")
    w = t.copy()
    net, turn = np.zeros(r.shape[0]), np.zeros(r.shape[0])
    for i, row in enumerate(r):
        grown = w * (1 + row)
        gross = grown.sum()
        drift = grown / gross
        if freq and (i + 1) % freq == 0:
            trade = np.abs(t - drift).sum()
            net[i] = gross * (1 - cost * trade) - 1
            turn[i] = 0.5 * trade
            w = t.copy()
        else:
            net[i] = gross - 1
            w = drift
    return net, turn


def numeric_risk_m39():
    return {
        "Risk Management: Value-at-Risk, Tail Risk and Stress Tests (M39)": (
            cornishFisherVaR, ewmaVolatility, ewmaVaR, ewmaCovariance, scaleVaRHorizon, parametricPortfolioVaR,
            monteCarloVaR, gpdFit, evtRisk, hillEstimator, componentVaR, incrementalVaR, esContribution,
            quantileLoss, stressTest, reverseStressTest, drawdownSeries, drawdownTable, ulcerIndex),
        "Financial: Performance and Factor Analysis (M39)": (
            sortinoRatio, omegaRatio, annualizeReturns, calmarRatio, trackingError, captureRatios, treynorRatio,
            jensenAlpha, modiglianiM2, factorRegression, capmRegression, rollingBeta, pcaFactorModel, oasShrinkage,
            denoiseCovariance, brinsonAttribution),
        "Financial: Portfolio Construction and Rebalancing (M39)": (
            minVariancePortfolio, meanVariancePortfolio, maxDiversificationPortfolio, diversificationRatio,
            inverseVolatilityWeights, minTrackingErrorPortfolio, impliedEquilibriumReturns,
            blackLittermanPosterior, effectiveHoldings, effectiveNumberOfBets, portfolioTurnover, rebalanceTrades,
            rebalanceBandCheck, transactionCost, rebalanceBacktest),
    }
